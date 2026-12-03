"""Splits one saved session into two, e.g. when both scripts were read in a single capture.

Step 1, see where the pauses are (the longest pause is suggested as the cut point):
    python split_session.py --session data/sessions/20261126_134232_020

Step 2, cut at a time in seconds (e.g. the middle of that pause):
    python split_session.py --session data/sessions/20261126_134232_020 --at 36.5

This writes <session>_part1/audio.wav and <session>_part2/audio.wav, which can then be added with
make_session_manifest.py like any other session. The original folder is not changed.
"""

import argparse
import sys
import wave
from pathlib import Path


def speech_segments(a, rate: int = 16000, frame_ms: int = 30, min_pause_ms: int = 300) -> list[dict]:
    """Loudness-based speech/pause finder (numpy only; no onnxruntime needed).

    A frame counts as silence when it is quieter than the recording's noise floor (10th percentile
    of frame loudness) + 10 dB. Pauses shorter than min_pause_ms are ignored.
    """
    import numpy as np

    n = int(rate * frame_ms / 1000)
    frames = a[: len(a) // n * n].reshape(-1, n)
    db = 20 * np.log10(np.sqrt((frames**2).mean(axis=1)) + 1e-9)
    speech = db > np.percentile(db, 10) + 10
    segs, start, silent_run = [], None, 0
    min_pause_frames = min_pause_ms // frame_ms
    for i, is_speech in enumerate(speech):
        if is_speech:
            if start is None:
                start = i
            silent_run = 0
        elif start is not None:
            silent_run += 1
            if silent_run >= min_pause_frames:
                segs.append({"start": start * n, "end": (i - silent_run + 1) * n})
                start, silent_run = None, 0
    if start is not None:
        segs.append({"start": start * n, "end": len(speech) * n})
    return segs


def list_pauses(audio_path: Path) -> None:
    from faster_whisper.audio import decode_audio

    a = decode_audio(str(audio_path), sampling_rate=16000)
    segs = speech_segments(a)
    print(f"Audio: {len(a) / 16000:.1f} s, {len(segs)} speech segments\n")
    print("  #   start    end    pause before")
    prev_end = 0.0
    pauses = []
    for i, s in enumerate(segs, 1):
        start, end = s["start"] / 16000, s["end"] / 16000
        print(f"{i:3d} {start:7.2f} {end:7.2f}    {start - prev_end:5.2f} s")
        if i > 1:
            pauses.append((start - prev_end, prev_end, start))
        prev_end = end
    if pauses:
        length, p_start, p_end = max(pauses)
        print(f"\nLongest pause: {length:.2f} s between {p_start:.2f} and {p_end:.2f} s.")
        print(f"Suggested: --at {(p_start + p_end) / 2:.2f}  (check it is between the two scripts)")


def split(session: Path, at_s: float) -> None:
    src = session / "audio.wav"
    with wave.open(str(src), "rb") as w:
        params = w.getparams()
        frames = w.readframes(w.getnframes())
    bytes_per_frame = params.sampwidth * params.nchannels
    cut = int(at_s * params.framerate) * bytes_per_frame
    if not 0 < cut < len(frames):
        raise SystemExit(f"--at {at_s} is outside the audio (0 to {len(frames) / bytes_per_frame / params.framerate:.1f} s)")
    for suffix, data in (("_part1", frames[:cut]), ("_part2", frames[cut:])):
        out_dir = session.parent / (session.name + suffix)
        out_dir.mkdir(exist_ok=True)
        with wave.open(str(out_dir / "audio.wav"), "wb") as w:
            w.setparams(params)
            w.writeframes(data)
        print(f"Wrote {out_dir / 'audio.wav'} ({len(data) / bytes_per_frame / params.framerate:.1f} s)")


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--session", required=True, type=Path, help="session folder containing audio.wav")
    p.add_argument("--at", type=float, help="cut time in seconds; omit to list pauses")
    a = p.parse_args()
    if a.at is None:
        list_pauses(a.session / "audio.wav")
    else:
        split(a.session, a.at)


if __name__ == "__main__":
    main()
