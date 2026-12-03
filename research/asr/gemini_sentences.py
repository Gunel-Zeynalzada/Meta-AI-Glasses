"""Finds where each script sentence starts and ends in a recording WITHOUT a local Whisper model.

Alternative to find_sentences.py for computers without Whisper (it needs a 1.6 GB model download):
    1. the pause finder (split_session.speech_segments) lists every pause in the recording; a cut is only
       ever placed in the middle of a real pause, never inside speech
    2. Gemini (GEMINI_API_KEY) listens to the whole recording once and gives a rough start/end per sentence
    3. each boundary between two sentences is snapped to the pause nearest Gemini's time
Gemini's times only need to be right to about a second; the pause decides the exact cut.

Example:
    python gemini_sentences.py --manifest manifests/partner2.csv

Writes sentences.json next to each audio.wav, in the same format as find_sentences.py
(contiguous sentences, cut halfway through the pause between them). Check the printed table: each
line shows the pause the cut was snapped to and how far it was from Gemini's estimate.
"""

import argparse
import base64
import json
import re
import sys
from pathlib import Path

from openai import OpenAI

from common import read_manifest
from openai_pipeline import LANG_NAME, RATE, split_sentences, wav_bytes
from router_pipeline import PROVIDERS, load_key, read_wav
from split_session import speech_segments


def gemini_times(client: OpenAI, model: str, audio, sents: list[str], lang: str) -> list[dict]:
    numbered = "\n".join(f"{i}. {s}" for i, s in enumerate(sents, 1))
    prompt = (f"This {LANG_NAME[lang]} recording contains these {len(sents)} sentences, read aloud in this order:\n{numbered}\n\n"
              "For each sentence give the time in seconds from the start of the recording where it starts and ends. "
              'Reply with JSON only, a list like [{"n": 1, "start": 0.0, "end": 0.0}, ...].')
    resp = client.chat.completions.create(model=model, temperature=0, max_tokens=2000, messages=[{"role": "user", "content": [
        {"type": "text", "text": prompt},
        {"type": "input_audio", "input_audio": {"data": base64.b64encode(wav_bytes(audio)).decode(), "format": "wav"}}]}],
        extra_body={"reasoning_effort": "none"})
    text = resp.choices[0].message.content or ""
    m = re.search(r"\[.*\]", text, re.S)
    if not m:
        raise SystemExit(f"Gemini gave no JSON list:\n{text[:500]}")
    times = sorted(json.loads(m.group(0)), key=lambda d: d["n"])
    if len(times) != len(sents):
        raise SystemExit(f"Gemini gave {len(times)} sentences, expected {len(sents)}")
    return times


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--manifest", required=True, type=Path)
    p.add_argument("--model", default="gemini-3.1-flash-lite")
    p.add_argument("--force", action="store_true", help="redo recordings that already have sentences.json")
    a = p.parse_args()
    prov = PROVIDERS["gemini"]
    client = OpenAI(base_url=prov["base_url"], api_key=load_key(prov["key"]), timeout=180, max_retries=2)

    for r in read_manifest(a.manifest):
        out = Path(r["audio_path"]).with_name("sentences.json")
        if out.exists() and not a.force:
            print(f"{r['id']}: sentences.json exists (use --force to redo)")
            continue
        audio = read_wav(r["audio_path"])
        dur = len(audio) / RATE
        sents = split_sentences(r["reference"])
        segs = [(s["start"] / RATE, s["end"] / RATE) for s in speech_segments(audio)]
        pauses = [((segs[i][1] + segs[i + 1][0]) / 2, segs[i + 1][0] - segs[i][1]) for i in range(len(segs) - 1)]
        times = gemini_times(client, a.model, audio, sents, r["language"])

        # boundary k lies between sentence k and k+1: estimate = middle of Gemini's end(k) and start(k+1)
        cuts, used = [], set()
        print(f"\n{r['id']} ({dur:.1f} s, {len(segs)} speech chunks, {len(pauses)} pauses)")
        for k in range(len(sents) - 1):
            est = (float(times[k]["end"]) + float(times[k + 1]["start"])) / 2
            lo = cuts[-1] if cuts else 0.0
            options = [(abs(mid - est), j, mid, gap) for j, (mid, gap) in enumerate(pauses) if mid > lo and j not in used]
            if not options:
                raise SystemExit(f"  no pause left for boundary {k + 1}")
            _, j, mid, gap = min(options)
            used.add(j)
            cuts.append(mid)
            print(f"  cut {k + 1:2d}|{k + 2:<2d} Gemini {est:6.2f} s -> pause at {mid:6.2f} s "
                  f"(pause {gap:.2f} s, moved {mid - est:+.2f} s)")
        if cuts != sorted(cuts):
            raise SystemExit("  cuts are out of order; check this recording by hand")

        first = max(0.0, segs[0][0] - 0.2) if segs else 0.0
        last = min(dur, segs[-1][1] + 0.3) if segs else dur
        edges = [first, *cuts, last]
        result = {"model": f"{a.model}+pauses", "sentences": [
            {"start": round(edges[i], 2), "end": round(edges[i + 1], 2), "text": s,
             "gemini_start": times[i]["start"], "gemini_end": times[i]["end"]} for i, s in enumerate(sents)]}
        out.write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
        for i, s in enumerate(result["sentences"], 1):
            print(f"  {i:2d}. {s['start']:6.2f}-{s['end']:6.2f}  ({s['end'] - s['start']:4.2f} s)  {s['text'][:60]}")
        print(f"  saved {out}")


if __name__ == "__main__":
    main()
