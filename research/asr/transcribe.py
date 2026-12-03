"""Transcribes every audio file in a manifest with a Whisper model (faster-whisper).

Example:
    python transcribe.py --manifest manifests/fleurs.csv --model large-v3
    python transcribe.py --manifest manifests/glasses.csv --model large-v3-turbo --language given

--language auto   Whisper detects the language itself (what the real system must do; the result
                  also shows whether detection was right)
--language given  the manifest's language is forced (measures recognition alone)

Output: results/<manifest>__<model>__<language-mode>.csv with one row per file:
reference, hypothesis, detected language, audio duration, processing time and real-time factor.
"""

import argparse
import sys
import time
from pathlib import Path

from faster_whisper import WhisperModel

from common import read_manifest, write_rows

RESULT_FIELDS = [
    "id", "source", "condition", "language", "detected_language", "language_probability",
    "reference", "hypothesis", "duration_s", "processing_s", "rtf", "model", "language_mode",
]


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--manifest", required=True, type=Path)
    p.add_argument("--model", default="large-v3", help="e.g. large-v3, large-v3-turbo, small, base")
    p.add_argument("--language", choices=["auto", "given"], default="auto")
    p.add_argument("--device", default="cpu", help="cpu or cuda")
    p.add_argument("--compute-type", default="int8", help="int8 for CPU; float16 for a large GPU")
    p.add_argument("--beam-size", type=int, default=5)
    p.add_argument("--no-vad", action="store_true", help="disable Silero VAD silence removal")
    p.add_argument("--limit", type=int, default=0, help="only the first N rows (quick test)")
    p.add_argument("--out", type=Path, default=None)
    a = p.parse_args()

    rows = read_manifest(a.manifest)
    if a.limit:
        rows = rows[: a.limit]
    out = a.out or Path("results") / f"{a.manifest.stem}__{a.model}__{a.language}.csv"

    print(f"Loading {a.model} on {a.device} ({a.compute_type}); first run downloads the model...", flush=True)
    t0 = time.perf_counter()
    model = WhisperModel(a.model, device=a.device, compute_type=a.compute_type)
    print(f"Model loaded in {time.perf_counter() - t0:.1f} s", flush=True)

    results = []
    for i, r in enumerate(rows, 1):
        start = time.perf_counter()
        segments, info = model.transcribe(
            r["audio_path"],
            language=r["language"] if a.language == "given" else None,
            beam_size=a.beam_size,
            vad_filter=not a.no_vad,
            condition_on_previous_text=False,  # avoids runaway repetition on long/noisy audio
        )
        hypothesis = " ".join(s.text.strip() for s in segments)  # segments is lazy: decoding happens here
        elapsed = time.perf_counter() - start
        rtf = elapsed / info.duration if info.duration else 0.0
        results.append(
            {
                "id": r["id"], "source": r["source"], "condition": r["condition"], "language": r["language"],
                "detected_language": info.language, "language_probability": f"{info.language_probability:.3f}",
                "reference": r["reference"], "hypothesis": hypothesis,
                "duration_s": f"{info.duration:.2f}", "processing_s": f"{elapsed:.2f}", "rtf": f"{rtf:.3f}",
                "model": a.model, "language_mode": a.language,
            }
        )
        print(f"[{i}/{len(rows)}] {r['id']} ({r['language']}->{info.language}) {elapsed:.1f}s: {hypothesis[:80]}", flush=True)
        write_rows(out, RESULT_FIELDS, results)  # rewritten each time, so a stopped run keeps its results

    print(f"Wrote {len(results)} results to {out}")


if __name__ == "__main__":
    main()
