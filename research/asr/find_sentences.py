"""Finds where each script sentence starts and ends in a glasses recording, and saves it.

A session is one recording of a whole reading script, and readers pause only briefly between
sentences, so pauses alone cannot reliably separate the sentences. This script runs a local Whisper
model with word timings, lines its words up with the script (the manifest's reference), and cuts
halfway between the last word of one sentence and the first word of the next. A sentence whose words
Whisper missed entirely gets a cut estimated from its length in words.

Example:
    python find_sentences.py --manifest manifests/glasses.csv

Writes sentences.json next to each recording's audio.wav, e.g.
    {"model": "large-v3-turbo", "sentences": [{"start": 2.71, "end": 5.83, "text": "...", "matched_words": 9}, ...]}
openai_pipeline.py then sends each sentence separately. Check the printed table: each line shows the
script sentence and what Whisper heard inside the cut.
"""

import argparse
import json
import re
import sys
from pathlib import Path

import jiwer
from faster_whisper import WhisperModel
from faster_whisper.audio import decode_audio

from common import normalize, read_manifest


GAP_S = 4.0  # a stretch this long without any recognised word is transcribed again on its own


def transcribe_words(model, samples, language: str, offset: float) -> list[dict]:
    segments, _ = model.transcribe(
        samples, language=language, word_timestamps=True, vad_filter=False,
        condition_on_previous_text=False, beam_size=5,
    )
    return [{"word": w.word, "start": w.start + offset, "end": w.end + offset}
            for s in segments for w in (s.words or [])]


def split_sentences(text: str) -> list[str]:
    return [s for s in re.split(r"(?<=[.?!])\s+", text.strip()) if s]


def find_bounds(words: list[dict], sentences: list[str], lang: str, duration: float) -> list[dict]:
    """words: [{"word", "start", "end"}] from Whisper. Returns one {"start", "end", ...} per sentence."""
    ref_words, ref_sentence = [], []
    for k, s in enumerate(sentences):
        for w in normalize(s, lang).split():
            ref_words.append(w)
            ref_sentence.append(k)
    hyp = []  # (normalised word, start, end); one Whisper word can normalise to several
    for w in words:
        for part in normalize(w["word"], lang).split():
            hyp.append((part, w["start"], w["end"]))

    # ref word index -> hyp word index, for words that line up (correct or substituted)
    match = {}
    if hyp:
        out = jiwer.process_words(" ".join(ref_words), " ".join(h[0] for h in hyp))
        for chunk in out.alignments[0]:
            if chunk.type in ("equal", "substitute"):
                for d in range(chunk.ref_end_idx - chunk.ref_start_idx):
                    match[chunk.ref_start_idx + d] = chunk.hyp_start_idx + d

    n = len(sentences)
    first = [None] * n  # time the first matched word of each sentence starts
    last = [None] * n   # time the last matched word ends
    hyp_idx = [[] for _ in range(n)]
    for r, h in sorted(match.items()):
        k = ref_sentence[r]
        hyp_idx[k].append(h)
        if first[k] is None:
            first[k] = hyp[h][1]
        last[k] = hyp[h][2]

    # cut between consecutive sentences: halfway between last word of k-1 and first word of k
    cuts = [0.0] + [None] * (n - 1) + [duration]
    for k in range(1, n):
        if last[k - 1] is not None and first[k] is not None and first[k] >= last[k - 1]:
            cuts[k] = (last[k - 1] + first[k]) / 2
    # unknown cuts: spread between known neighbours in proportion to sentence length in words
    counts = [ref_sentence.count(k) for k in range(n)]
    k = 1
    while k < n:
        if cuts[k] is not None:
            k += 1
            continue
        lo = k - 1
        hi = k
        while cuts[hi] is None:
            hi += 1
        total = sum(counts[lo:hi])
        acc = 0
        for j in range(k, hi):
            acc += counts[j - 1]
            cuts[j] = cuts[lo] + (cuts[hi] - cuts[lo]) * acc / total
        k = hi
    # trim leading/trailing silence of the first and last sentence to the words heard
    starts = cuts[:-1]
    ends = cuts[1:]
    if first[0] is not None and first[0] < ends[0]:
        starts[0] = max(0.0, first[0] - 2.0)  # generous: the first word is often the one missed
    if last[-1] is not None and last[-1] > starts[-1]:
        ends[-1] = min(duration, last[-1] + 0.3)

    result = []
    for k in range(n):
        heard = " ".join(hyp[h][0] for h in range(len(hyp)) if starts[k] <= hyp[h][1] < ends[k])
        result.append({
            "start": round(starts[k], 2), "end": round(ends[k], 2), "text": sentences[k],
            "matched_words": len(hyp_idx[k]), "words": counts[k], "heard": heard,
        })
    return result


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--manifest", required=True, type=Path)
    p.add_argument("--model", default="large-v3-turbo")
    p.add_argument("--force", action="store_true", help="redo recordings that already have sentences.json")
    a = p.parse_args()

    rows = [r for r in read_manifest(a.manifest) if r["source"] != "fleurs"]
    model = None
    for r in rows:
        audio = Path(r["audio_path"])
        out = audio.with_name("sentences.json")
        if out.exists() and not a.force:
            print(f"{r['id']}: already has {out.name} (use --force to redo)")
            continue
        if model is None:
            print(f"Loading {a.model}...", flush=True)
            model = WhisperModel(a.model, device="cpu", compute_type="int8")
        samples = decode_audio(str(audio), sampling_rate=16000)
        duration = len(samples) / 16000
        words = transcribe_words(model, samples, r["language"], 0.0)
        # Whisper sometimes skips a long stretch (seen at the start of a recording). Transcribe any
        # stretch of more than GAP_S seconds without words again on its own and add what it finds.
        edges = [0.0] + [t for w in words for t in (w["start"], w["end"])] + [duration]
        for lo, hi in zip(edges[::2], edges[1::2]):
            if hi - lo > GAP_S:
                words += transcribe_words(model, samples[int(lo * 16000): int(hi * 16000)], r["language"], lo)
        words.sort(key=lambda w: w["start"])
        sentences = split_sentences(r["reference"])
        bounds = find_bounds(words, sentences, r["language"], duration)
        out.write_text(json.dumps({"model": a.model, "sentences": bounds}, ensure_ascii=False, indent=1), encoding="utf-8")

        print(f"\n{r['id']} ({duration:.1f} s) -> {out}")
        for k, b in enumerate(bounds, 1):
            flag = "" if b["matched_words"] else "   <- estimated (Whisper missed this sentence)"
            print(f"  {k:2d}. {b['start']:6.2f}-{b['end']:6.2f}  {b['text'][:50]}{flag}")
            print(f"      heard: {b['heard'][:70]}")


if __name__ == "__main__":
    main()
