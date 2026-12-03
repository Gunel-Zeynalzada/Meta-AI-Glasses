"""Runs the paper's cascade y = TTS(MT(ASR(s))) with three separate OpenAI API calls, and times each step.

For every sentence of every recording in a manifest:
    1. speech-to-text   (OpenAI transcription model)      -> source text
    2. translation      (OpenAI chat model, temperature 0) -> target text
    3. text-to-speech   (OpenAI speech model, streamed)    -> target speech (saved as .wav)
The steps run one after another, exactly as the app would run them after a sentence ends.

Example (key in the environment variable OPENAI_API_KEY, or in research/asr/.env):
    python openai_pipeline.py --manifest manifests/glasses.csv
    python openai_pipeline.py --list-models

Sentences: FLEURS files are one sentence each. A glasses session is one long recording of a whole
script, so it is cut at the longest pauses into as many pieces as the script has sentences
(--no-split sends the whole recording as one piece instead).

Delay measured per sentence (what the wearer waits after the speaker stops talking):
    delay = speech-to-text time + translation time + time until the first translated audio arrives
It includes the internet round trips from this computer. It does NOT include getting the audio from
the glasses to the phone, or detecting that the sentence has ended.

Outputs (in results/):
    <manifest>__openai-<asr model>__<mode>.csv   speech-to-text, same format as transcribe.py, so
                                                 evaluate.py scores it next to Whisper
    openai/<manifest>__<asr model>__<mode>__sentences.csv   per sentence: texts and step times
    openai/<manifest>__<asr model>__<mode>__audio/          the translated speech, to listen to
Then prints the delay per step and the translation quality (BLEU, chrF) per recording group.
"""

import argparse
import io
import json
import os
import re
import statistics
import sys
import time
import wave
from collections import defaultdict
from pathlib import Path

import numpy as np
import sacrebleu
from openai import OpenAI

from common import ASR_DIR, read_manifest, write_rows
from split_session import speech_segments

RATE = 16000
TTS_RATE = 24000  # OpenAI "pcm" speech output: 24 kHz, 16-bit, mono
LANG_NAME = {"en": "English", "az": "Azerbaijani"}
OTHER = {"en": "az", "az": "en"}
# The reading scripts are line-by-line translations of each other: the reference translation of a
# session in one language is the other language's script.
SCRIPTS = {"en": ASR_DIR / "scripts" / "en_script.txt", "az": ASR_DIR / "scripts" / "az_script.txt"}

ASR_FIELDS = [
    "id", "source", "condition", "language", "detected_language", "language_probability",
    "reference", "hypothesis", "duration_s", "processing_s", "rtf", "model", "language_mode",
]
SENTENCE_FIELDS = [
    "id", "sentence", "source", "condition", "language", "target_language", "audio_s",
    "asr_s", "mt_s", "tts_first_audio_s", "tts_total_s", "delay_s",
    "transcript", "translation", "reference_translation", "tts_audio_s", "tts_file",
    "asr_model", "mt_model", "tts_model", "language_mode",
]


def load_api_key() -> None:
    """Takes OPENAI_API_KEY from the environment, or else from a line OPENAI_API_KEY=... in .env."""
    if os.environ.get("OPENAI_API_KEY"):
        return
    env = ASR_DIR / ".env"
    if env.exists():
        for line in env.read_text(encoding="utf-8-sig").splitlines():
            key, _, value = line.partition("=")
            if key.strip() == "OPENAI_API_KEY" and value.strip():
                os.environ["OPENAI_API_KEY"] = value.strip().strip('"').strip("'")
                return
    raise SystemExit(
        "No OpenAI API key. Create research/asr/.env containing one line:\n"
        "    OPENAI_API_KEY=sk-...\n"
        "(or set the OPENAI_API_KEY environment variable)."
    )


def split_sentences(text: str) -> list[str]:
    return [s for s in re.split(r"(?<=[.?!])\s+", text.strip()) if s]


def sentence_bounds(audio: np.ndarray, n: int, min_piece_s: float = 1.0, min_blip_s: float = 0.1) -> list[tuple[int, int]]:
    """Finds where the n read sentences of a recording are: returns n (start, end) sample ranges.

    Speech/pause detection comes from split_session (loudness). Readers pause only briefly between
    sentences, and noise makes tiny "speech" blips, so: blips shorter than min_blip_s are dropped, then
    the n-1 cut points are the pauses with the largest total length such that every piece lasts at least
    min_piece_s (chosen exactly by dynamic programming). Returns [] if that is impossible.
    """
    segs = [s for s in speech_segments(audio, rate=RATE) if (s["end"] - s["start"]) >= min_blip_s * RATE]
    m, min_len = len(segs), min_piece_s * RATE
    if n < 1 or m < n:
        return []
    # best[k][j]: best total pause length when segments 0..j-1 form k pieces (the last ending at j-1).
    neg = float("-inf")
    best = [[neg] * (m + 1) for _ in range(n + 1)]
    back = [[0] * (m + 1) for _ in range(n + 1)]
    best[0][0] = 0.0
    for k in range(1, n + 1):
        for j in range(k, m + 1):
            for i in range(k - 1, j):  # piece k = segments i..j-1
                if best[k - 1][i] == neg or segs[j - 1]["end"] - segs[i]["start"] < min_len:
                    continue
                gap = segs[i]["start"] - segs[i - 1]["end"] if i > 0 else 0
                if best[k - 1][i] + gap > best[k][j]:
                    best[k][j], back[k][j] = best[k - 1][i] + gap, i
    if best[n][m] == neg:
        return []
    bounds, j = [], m
    for k in range(n, 0, -1):
        i = back[k][j]
        bounds.append((segs[i]["start"], segs[j - 1]["end"]))
        j = i
    return bounds[::-1]


def cut_into_sentences(audio: np.ndarray, n: int) -> list[np.ndarray]:
    """Cuts a recording of n read sentences into n pieces (0.15 s kept around speech); [audio] if it fails."""
    bounds = sentence_bounds(audio, n) if n > 1 else []
    pad = int(0.15 * RATE)
    return [audio[max(0, s - pad): e + pad] for s, e in bounds] or [audio]


def wav_bytes(samples: np.ndarray, rate: int = RATE) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes((np.clip(samples, -1, 1) * 32767).astype("<i2").tobytes())
    return buf.getvalue()


def run_sentence(client: OpenAI, a, audio: np.ndarray, lang: str) -> dict:
    target = OTHER[lang]

    t = time.perf_counter()
    asr = client.audio.transcriptions.create(
        model=a.asr_model,
        file=("sentence.wav", wav_bytes(audio), "audio/wav"),
        language=lang if a.language == "given" else None,
        response_format="json",
        temperature=0,
    )
    transcript = asr.text.strip()
    asr_s = time.perf_counter() - t

    t = time.perf_counter()
    mt_args = {}
    if a.reasoning_effort:
        mt_args["reasoning_effort"] = a.reasoning_effort
    elif not a.mt_model.startswith(("gpt-5", "gpt-6", "o")):  # newer models may reject temperature
        mt_args["temperature"] = 0
    mt = client.chat.completions.create(
        model=a.mt_model,
        messages=[
            {"role": "system", "content": (
                f"You translate spoken {LANG_NAME[lang]} into {LANG_NAME[target]} for a live conversation. "
                f"Reply with the {LANG_NAME[target]} translation only, nothing else."
            )},
            {"role": "user", "content": transcript or "."},
        ],
        **mt_args,
    )
    translation = (mt.choices[0].message.content or "").strip()
    mt_s = time.perf_counter() - t

    t = time.perf_counter()
    first, pcm = None, bytearray()
    tts_args = {}
    if a.tts_model.startswith("gpt-"):  # tts-1 / tts-1-hd do not take instructions
        tts_args["instructions"] = f"Speak in natural, clear {LANG_NAME[target]} at a normal conversational pace."
    with client.audio.speech.with_streaming_response.create(
        model=a.tts_model, voice=a.voice, input=translation or ".", response_format="pcm", **tts_args,
    ) as resp:
        for chunk in resp.iter_bytes():
            if chunk and first is None:
                first = time.perf_counter() - t
            pcm.extend(chunk)
    tts_total = time.perf_counter() - t

    return {
        "transcript": transcript, "translation": translation, "mt_model_resolved": mt.model,
        "asr_s": asr_s, "mt_s": mt_s, "tts_first_audio_s": first or tts_total, "tts_total_s": tts_total,
        "pcm": bytes(pcm),
    }


def summarise(sentences: list[dict]) -> None:
    def stats(vals):
        vals = sorted(vals)
        p90 = vals[min(len(vals) - 1, int(round(0.9 * (len(vals) - 1))))]
        return f"median {statistics.median(vals):5.2f} s   90% {p90:5.2f} s   max {vals[-1]:5.2f} s"

    print("\n=== Delay per sentence (internet round trips from this computer included) ===")
    groups = defaultdict(list)
    for s in sentences:
        groups[f"{s['language']}->{s['target_language']}"].append(s)
        groups["all"].append(s)
    for name, rows in sorted(groups.items()):
        print(f"\n{name}  ({len(rows)} sentences)")
        for field, label in [("asr_s", "speech-to-text"), ("mt_s", "translation"),
                             ("tts_first_audio_s", "speech starts"), ("delay_s", "TOTAL DELAY")]:
            print(f"  {label:15s} {stats([float(r[field]) for r in rows])}")
        under = sum(float(r["delay_s"]) <= 3.0 for r in rows)
        print(f"  within 3 s (SR7 goal): {under}/{len(rows)}")

    print("\n=== Translation quality vs the other-language script (BLEU, chrF; higher is better) ===")
    by_group = defaultdict(list)
    for s in sentences:
        if s["reference_translation"]:
            by_group[(s["source"], s["condition"], s["language"])].append(s)
    for (source, condition, lang), rows in sorted(by_group.items()):
        hyps = [r["translation"] for r in rows]
        refs = [[r["reference_translation"] for r in rows]]
        bleu = sacrebleu.corpus_bleu(hyps, refs).score
        chrf = sacrebleu.corpus_chrf(hyps, refs).score
        print(f"  {source}/{condition} {lang}->{OTHER[lang]}: BLEU {bleu:5.1f}   chrF {chrf:5.1f}   ({len(rows)} sentences)")
    if not by_group:
        print("  (no reference translations for these recordings)")


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--manifest", type=Path)
    p.add_argument("--asr-model", default="gpt-transcribe")
    p.add_argument("--mt-model", default="gpt-6-luna")
    p.add_argument("--reasoning-effort", default=None,
                   help="for reasoning translation models (gpt-5*, gpt-6*), e.g. none or low; lower = faster")
    # gpt-4o-mini-tts is deprecated (shutdown announced for 6 Jan 2027); its replacement,
    # gpt-realtime-2.1-mini, only works through the Realtime API, not this speech endpoint.
    p.add_argument("--tts-model", default="gpt-4o-mini-tts-2025-12-15")
    p.add_argument("--voice", default="alloy")
    p.add_argument("--language", choices=["given", "auto"], default="given",
                   help="given: speech-to-text is told the language (the app's language choice); "
                        "auto: it is not. Translation direction always comes from the manifest.")
    p.add_argument("--no-split", action="store_true", help="send each glasses session as one piece")
    p.add_argument("--limit", type=int, default=0, help="only the first N recordings")
    p.add_argument("--list-models", action="store_true", help="list the speech/translation models this key can use")
    a = p.parse_args()

    load_api_key()
    client = OpenAI()

    if a.list_models:
        ids = sorted(m.id for m in client.models.list())
        for kw in ["transcribe", "whisper", "tts", "realtime", "luna", "gpt-6"]:
            print(f"{kw}: {', '.join(i for i in ids if kw in i) or '-'}")
        return
    if not a.manifest:
        p.error("--manifest is required")

    rows = read_manifest(a.manifest)
    if a.limit:
        rows = rows[: a.limit]
    scripts = {k: v.read_text(encoding="utf-8").splitlines() for k, v in SCRIPTS.items()}
    scripts = {k: [l.strip() for l in v if l.strip()] for k, v in scripts.items()}

    tag = f"{a.manifest.stem}__{a.asr_model}__{a.language}"
    asr_out = ASR_DIR / "results" / f"{a.manifest.stem}__openai-{a.asr_model}__{a.language}.csv"
    sent_out = ASR_DIR / "results" / "openai" / f"{tag}__sentences.csv"
    audio_dir = ASR_DIR / "results" / "openai" / f"{tag}__audio"
    audio_dir.mkdir(parents=True, exist_ok=True)

    print(f"speech-to-text: {a.asr_model} ({a.language})   translation: {a.mt_model}   "
          f"text-to-speech: {a.tts_model} ({a.voice})\n", flush=True)
    from faster_whisper.audio import decode_audio  # here, so router_pipeline.py can import this file without it
    asr_rows, sentences = [], []
    for n, r in enumerate(rows, 1):
        lang, target = r["language"], OTHER[r["language"]]
        audio = decode_audio(r["audio_path"], sampling_rate=RATE)
        ref_sents = split_sentences(r["reference"])
        # Reference translations exist when the recording is one of the reading scripts.
        script_ref = ref_sents and [normalize_line(s) for s in ref_sents] == [normalize_line(s) for s in scripts[lang]]
        saved = Path(r["audio_path"]).with_name("sentences.json")
        if r["source"] == "fleurs" or a.no_split:
            pieces = [audio]
        elif saved.exists() and len(json.loads(saved.read_text(encoding="utf-8"))["sentences"]) == len(ref_sents):
            # cut points found by find_sentences.py (Whisper word timings lined up with the script)
            pieces = [audio[int(b["start"] * RATE): int(b["end"] * RATE)]
                      for b in json.loads(saved.read_text(encoding="utf-8"))["sentences"]]
        else:
            print(f"  {r['id']}: no sentences.json (run find_sentences.py); cutting at pauses instead")
            pieces = cut_into_sentences(audio, len(ref_sents))
            if len(pieces) != len(ref_sents):
                print(f"  {r['id']}: could not find {len(ref_sents)} sentences; sending it as one piece")
        if script_ref and len(pieces) == len(ref_sents):
            ref_tr = scripts[target]
        elif script_ref and len(pieces) == 1:
            ref_tr = [" ".join(scripts[target])]
        else:
            ref_tr = [""] * len(pieces)

        print(f"[{n}/{len(rows)}] {r['id']} ({lang}->{target}, {len(audio) / RATE:.1f} s, {len(pieces)} piece(s))", flush=True)
        texts, total_asr = [], 0.0
        for i, piece in enumerate(pieces, 1):
            res = run_sentence(client, a, piece, lang)
            delay = res["asr_s"] + res["mt_s"] + res["tts_first_audio_s"]
            tts_file = audio_dir / f"{r['id']}__{i:02d}.wav"
            tts_file.write_bytes(wav_bytes(np.frombuffer(res["pcm"], "<i2").astype(np.float32) / 32768, TTS_RATE))
            texts.append(res["transcript"])
            total_asr += res["asr_s"]
            sentences.append({
                "id": r["id"], "sentence": i, "source": r["source"], "condition": r["condition"],
                "language": lang, "target_language": target, "audio_s": f"{len(piece) / RATE:.2f}",
                "asr_s": f"{res['asr_s']:.3f}", "mt_s": f"{res['mt_s']:.3f}",
                "tts_first_audio_s": f"{res['tts_first_audio_s']:.3f}", "tts_total_s": f"{res['tts_total_s']:.3f}",
                "delay_s": f"{delay:.3f}", "transcript": res["transcript"], "translation": res["translation"],
                "reference_translation": ref_tr[i - 1], "tts_audio_s": f"{len(res['pcm']) / 2 / TTS_RATE:.2f}",
                "tts_file": tts_file.relative_to(ASR_DIR).as_posix(), "asr_model": a.asr_model,
                "mt_model": res["mt_model_resolved"], "tts_model": a.tts_model, "language_mode": a.language,
            })
            print(f"   {i:2d}. delay {delay:4.1f} s (stt {res['asr_s']:.1f} + mt {res['mt_s']:.1f} + tts {res['tts_first_audio_s']:.1f})"
                  f"  {res['transcript'][:45]!r} -> {res['translation'][:45]!r}", flush=True)
            write_rows(sent_out, SENTENCE_FIELDS, sentences)  # rewritten each time: a stopped run keeps its results

        duration = len(audio) / RATE
        asr_rows.append({
            "id": r["id"], "source": r["source"], "condition": r["condition"], "language": lang,
            "detected_language": "", "language_probability": "", "reference": r["reference"],
            "hypothesis": " ".join(texts), "duration_s": f"{duration:.2f}", "processing_s": f"{total_asr:.2f}",
            "rtf": f"{total_asr / duration:.3f}", "model": f"openai-{a.asr_model}", "language_mode": a.language,
        })
        write_rows(asr_out, ASR_FIELDS, asr_rows)

    summarise(sentences)
    print(f"\nSpeech-to-text results: {asr_out.relative_to(ASR_DIR)}  (score with: python evaluate.py results/*.csv)")
    print(f"Per-sentence times and translations: {sent_out.relative_to(ASR_DIR)}")
    print(f"Translated speech to listen to: {audio_dir.relative_to(ASR_DIR)}")


def normalize_line(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip()


if __name__ == "__main__":
    main()
