"""Adds a saved app session (recorded with the glasses) to a manifest.

Recording protocol: read the sentences of a script file aloud, in order, during ONE capture, then
tap Save in the app and copy the session folder to the laptop:
    adb pull /sdcard/Android/data/az.ada.glassesav/files/sessions data/sessions

Example:
    python make_session_manifest.py --session data/sessions/20261126_101500_123 ^
        --script scripts/en_script.txt --language en --condition wearer_quiet ^
        --manifest manifests/glasses.csv --append

The whole session is evaluated as one unit (one WER per session). That is enough to compare
models and conditions; per-sentence scores can be added later with voice-activity segmentation.
"""

import argparse
from pathlib import Path

from common import manifest_audio_path, MANIFEST_FIELDS, write_rows


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--session", required=True, type=Path, help="session folder containing audio.wav")
    p.add_argument("--script", required=True, type=Path, help="text file: the sentences that were read, one per line")
    p.add_argument("--language", required=True, choices=["en", "az"])
    p.add_argument("--condition", default="unspecified", help="label, e.g. wearer_quiet, partner_1m, overlap")
    p.add_argument("--manifest", required=True, type=Path)
    p.add_argument("--append", action="store_true", help="add to an existing manifest instead of replacing it")
    a = p.parse_args()

    audio = a.session / "audio.wav"
    if not audio.exists():
        raise SystemExit(f"{audio} not found (did you Save the capture and adb pull it?)")
    lines = [ln.strip() for ln in a.script.read_text(encoding="utf-8").splitlines() if ln.strip()]
    if not lines:
        raise SystemExit(f"{a.script} is empty")

    row = {
        "id": f"{a.session.name}_{a.language}_{a.condition}",
        "audio_path": manifest_audio_path(audio),
        "language": a.language,
        "reference": " ".join(lines),
        "source": "glasses",
        "condition": a.condition,
    }
    write_rows(a.manifest, MANIFEST_FIELDS, [row], append=a.append)
    print(f"Added {row['id']} ({len(lines)} sentences) to {a.manifest}")


if __name__ == "__main__":
    main()
