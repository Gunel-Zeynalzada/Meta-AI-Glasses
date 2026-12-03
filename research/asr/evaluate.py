"""Scores transcription results: WER, CER, language-detection accuracy and speed.

Example:
    python evaluate.py results/*.csv
    python evaluate.py results/fleurs__large-v3__auto.csv --details

WER/CER are corpus-level (total errors / total reference words or characters) per group of
model + language mode + source + condition + language, after common.normalize() on both sides.
CER matters for Azerbaijani: one wrong suffix makes a whole long word wrong in WER.
"""

import argparse
import statistics
import sys
from collections import defaultdict
from pathlib import Path

import jiwer

from common import normalize, read_manifest, write_rows

SUMMARY_FIELDS = [
    "model", "language_mode", "source", "condition", "language", "files", "ref_words",
    "wer", "cer", "language_id_accuracy", "median_processing_s", "mean_rtf",
]


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("results", nargs="+", type=Path)
    p.add_argument("--details", action="store_true", help="print each file's normalised reference and hypothesis")
    p.add_argument("--out", type=Path, default=Path("results/summary.csv"))
    a = p.parse_args()

    # PowerShell does not expand wildcards for Python, so expand "results/*.csv" here.
    paths = []
    for arg in a.results:
        paths.extend(sorted(arg.parent.glob(arg.name)) if any(c in arg.name for c in "*?[") else [arg])

    groups = defaultdict(list)
    for path in paths:
        if path.name == a.out.name:
            continue
        for r in read_manifest(path):
            key = (r["model"], r["language_mode"], r["source"], r["condition"], r["language"])
            groups[key].append(r)

    summary = []
    for key, rows in sorted(groups.items()):
        lang = key[4]
        refs, hyps = [], []
        for r in rows:
            ref, hyp = normalize(r["reference"], lang), normalize(r["hypothesis"], lang)
            if not ref:
                continue
            refs.append(ref)
            hyps.append(hyp)
            if a.details:
                print(f"\n{r['id']}\n  REF: {ref}\n  HYP: {hyp}")
        if not refs:
            continue
        wer = jiwer.wer(refs, hyps)
        cer = jiwer.cer(refs, hyps)
        lid = sum(r["detected_language"] == r["language"] for r in rows) / len(rows)
        summary.append(
            {
                "model": key[0], "language_mode": key[1], "source": key[2], "condition": key[3], "language": lang,
                "files": len(rows), "ref_words": sum(len(x.split()) for x in refs),
                "wer": f"{wer:.3f}", "cer": f"{cer:.3f}", "language_id_accuracy": f"{lid:.3f}",
                "median_processing_s": f"{statistics.median(float(r['processing_s']) for r in rows):.2f}",
                "mean_rtf": f"{statistics.mean(float(r['rtf']) for r in rows):.3f}",
            }
        )

    print(f"\n{'model':<16}{'mode':<7}{'source':<9}{'condition':<14}{'lang':<5}{'files':>6}{'WER':>8}{'CER':>8}{'LID':>7}{'med s':>8}{'RTF':>7}")
    for s in summary:
        print(
            f"{s['model']:<16}{s['language_mode']:<7}{s['source']:<9}{s['condition']:<14}{s['language']:<5}"
            f"{s['files']:>6}{float(s['wer']):>8.1%}{float(s['cer']):>8.1%}{float(s['language_id_accuracy']):>7.0%}"
            f"{float(s['median_processing_s']):>8.2f}{float(s['mean_rtf']):>7.2f}"
        )
    write_rows(a.out, SUMMARY_FIELDS, summary)
    print(f"\nSummary written to {a.out}  (RTF < 1 = faster than real time)")


if __name__ == "__main__":
    main()
