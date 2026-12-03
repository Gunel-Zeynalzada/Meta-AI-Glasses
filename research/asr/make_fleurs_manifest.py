"""Downloads a sample of the FLEURS test set (Google) and writes a manifest for it.

FLEURS is the benchmark the paper cites for Whisper's Azerbaijani WER. Each language's test audio
is one archive (Azerbaijani ~590 MB, English ~290 MB). It is downloaded once into the Hugging Face
cache; only the selected sentences are extracted into data/fleurs/.

Example (50 sentences per language, one speaker per sentence):
    python make_fleurs_manifest.py --n 50 --manifest manifests/fleurs.csv
"""

import argparse
import random
import sys
import tarfile
from pathlib import Path

from huggingface_hub import hf_hub_download

from common import manifest_audio_path, MANIFEST_FIELDS, write_rows

# FLEURS config name -> Whisper language code
LANGS = {"en_us": "en", "az_az": "az"}
REPO = "google/fleurs"


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--langs", nargs="+", default=list(LANGS), choices=list(LANGS))
    p.add_argument("--n", type=int, default=50, help="sentences per language (each a different sentence)")
    p.add_argument("--seed", type=int, default=0, help="random seed for which sentences are picked")
    p.add_argument("--out", type=Path, default=Path("data/fleurs"))
    p.add_argument("--manifest", type=Path, default=Path("manifests/fleurs.csv"))
    a = p.parse_args()

    rows = []
    for cfg in a.langs:
        lang = LANGS[cfg]
        tsv = hf_hub_download(REPO, f"data/{cfg}/test.tsv", repo_type="dataset")
        # TSV columns: sentence_id, file_name, raw_transcription, transcription, chars, num_samples, gender
        first_recording = {}
        for line in Path(tsv).read_text(encoding="utf-8").splitlines():
            cols = line.split("\t")
            if len(cols) >= 3 and cols[0] not in first_recording:
                first_recording[cols[0]] = (cols[1], cols[2])
        ids = sorted(first_recording)
        random.Random(a.seed).shuffle(ids)
        chosen = {first_recording[i][0]: (i, first_recording[i][1]) for i in ids[: a.n]}

        print(f"[{cfg}] downloading test audio archive (once; cached afterwards)...", flush=True)
        archive = hf_hub_download(REPO, f"data/{cfg}/audio/test.tar.gz", repo_type="dataset")
        out_dir = a.out / cfg
        out_dir.mkdir(parents=True, exist_ok=True)
        found = 0
        with tarfile.open(archive, "r:gz") as tar:
            for member in tar:
                name = Path(member.name).name
                if member.isfile() and name in chosen:
                    target = out_dir / name
                    if not target.exists():
                        src = tar.extractfile(member)
                        target.write_bytes(src.read())
                    sid, reference = chosen[name]
                    rows.append(
                        {
                            "id": f"fleurs_{cfg}_{sid}",
                            "audio_path": manifest_audio_path(target),
                            "language": lang,
                            "reference": reference,
                            "source": "fleurs",
                            "condition": "clean",
                        }
                    )
                    found += 1
                    if found == len(chosen):
                        break
        print(f"[{cfg}] {found} sentences extracted to {out_dir}")

    write_rows(a.manifest, MANIFEST_FIELDS, rows)
    print(f"Wrote {len(rows)} rows to {a.manifest}")


if __name__ == "__main__":
    main()
