"""Shared helpers for the ASR evaluation scripts.

Manifest CSV format (one row per audio file to transcribe):
    id, audio_path, language, reference, source, condition
  - language:  "en" or "az" (Whisper language codes)
  - reference: the correct transcript (ground truth)
  - source:    where the audio comes from, e.g. "fleurs" or "glasses"
  - condition: free label for grouping results, e.g. "clean", "partner_1m", "snr5"
"""

import csv
import re
import unicodedata
from pathlib import Path

MANIFEST_FIELDS = ["id", "audio_path", "language", "reference", "source", "condition"]

# Folder of these scripts (research/asr). Manifests store audio paths relative to it, so the project
# folder can be moved without breaking them.
ASR_DIR = Path(__file__).resolve().parent

# Apostrophes are deleted ("don't" -> "dont"); all other punctuation/symbols become spaces.
_APOSTROPHES = "'’ʼ`"


def normalize(text: str, language: str) -> str:
    """Normalises text the same way for references and hypotheses before computing WER/CER.

    - Unicode NFC, so 'ə' typed in different ways compares equal
    - Azerbaijani-aware lowercase: 'I' -> 'ı' and 'İ' -> 'i' (Python's lower() alone gets this wrong)
    - punctuation and symbols removed, whitespace collapsed
    Numbers are NOT converted ("10" vs "ten" counts as an error); keep that in mind when writing scripts.
    """
    text = unicodedata.normalize("NFC", text or "")
    if language == "az":
        text = text.replace("I", "ı").replace("İ", "i")
    text = text.lower()
    out = []
    for ch in text:
        if ch in _APOSTROPHES:
            continue
        cat = unicodedata.category(ch)
        out.append(" " if cat.startswith("P") or cat.startswith("S") else ch)
    return re.sub(r"\s+", " ", "".join(out)).strip()


def manifest_audio_path(audio: Path) -> str:
    """Path to store in a manifest: relative to ASR_DIR when the audio is inside it."""
    audio = audio.resolve()
    try:
        return audio.relative_to(ASR_DIR).as_posix()
    except ValueError:
        return str(audio)


def _resolve_audio_path(stored: str) -> str:
    """Turns a manifest audio path into a usable absolute path.

    Relative paths are taken from ASR_DIR. Old absolute paths that point into a previous location of
    research/asr (e.g. before the project folder was moved) are remapped to the current one.
    """
    p = Path(stored)
    if not p.is_absolute():
        return str(ASR_DIR / p)
    if p.exists():
        return stored
    m = re.search(r"[\\/]research[\\/]asr[\\/](.+)$", stored)
    return str(ASR_DIR / Path(m.group(1).replace("\\", "/"))) if m else stored


def read_manifest(path: Path) -> list[dict]:
    """Reads a manifest or results CSV; audio_path (if present) is resolved to an absolute path."""
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        if r.get("audio_path"):
            r["audio_path"] = _resolve_audio_path(r["audio_path"])
    return rows


def write_rows(path: Path, fields: list[str], rows: list[dict], append: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    exists = path.exists() and path.stat().st_size > 0
    with open(path, "a" if append else "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        if not (append and exists):
            w.writeheader()
        w.writerows(rows)
