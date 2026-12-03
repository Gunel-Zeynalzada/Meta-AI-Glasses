"""Direct speech-to-speech translation with a Gemini Live model, timed the way a live conversation would be.

Instead of three separate steps (speech-to-text -> translation -> text-to-speech), the sentence's audio is
streamed into ONE live session and translated speech comes back. For each script sentence of each recording:
    1. the sentence audio is sent in 100 ms chunks at real-time speed (as if the person were speaking now),
       followed by silence until the translated speech has stopped;
    2. start = first translated speech heard, minus the end of the source speech (negative = the translation
               began while the speaker was still talking: the translate models interpret simultaneously)
       end   = last translated speech heard, minus the end of the source speech: when the wearer has heard the
               whole translated sentence. Compare it with the cascade's delay + length of the spoken translation.
The model also returns text: what it heard (input transcript) and what it said (output transcript). Those are
scored like the other stages: WER/CER of what it heard, chrF/BLEU of what it said against the other-language
script, so the results sit next to the separate-step tests in results/stages/.

Two kinds of model:
    *translate*  models: a dedicated translation mode (translation_config with the target language)
    other live models  : a normal live model told by a system instruction to only translate

Examples:
    python live_translate.py --manifest manifests/partner2.csv --model gemini-3.5-live-translate-preview --limit 2
    python live_translate.py --manifest manifests/partner2.csv --model gemini-3.5-live-translate-preview
    python live_translate.py --manifest manifests/partner2.csv --summary

Outputs (results/live/): <manifest>__<model>.csv (one row per sentence) and <manifest>__<model>_audio/ (the
translated speech as .wav, to listen to).
"""

import argparse
import asyncio
import csv
import statistics
import sys
import time
import wave
from pathlib import Path

import jiwer
import numpy as np
import sacrebleu
from google import genai
from google.genai import types

from common import ASR_DIR, normalize, write_rows
from openai_pipeline import LANG_NAME, OTHER, RATE
from router_pipeline import load_key
from stage_benchmark import safe, sentences

OUT = ASR_DIR / "results" / "live"
FIELDS = ["model", "id", "language", "sentence", "audio_s", "start_s", "end_s", "input_transcript",
          "output_transcript", "reference_source", "reference_target", "out_audio_s", "error"]
CHUNK_S = 0.1          # audio is sent in 100 ms pieces, like a microphone stream
TIMEOUT_S = 20.0       # stop waiting for a sentence this long after its speech ends
OUT_RATE = 24000       # Live models return 16-bit PCM at 24 kHz


def config(model: str, target: str) -> types.LiveConnectConfig:
    common = dict(
        response_modalities=["AUDIO"],
        input_audio_transcription=types.AudioTranscriptionConfig(),
        output_audio_transcription=types.AudioTranscriptionConfig(),
    )
    if "translate" in model:
        return types.LiveConnectConfig(
            **common, translation_config=types.TranslationConfig(target_language_code=target, echo_target_language=False))
    return types.LiveConnectConfig(
        **common,
        system_instruction=f"You are a live interpreter. Whatever the user says, say it again in {LANG_NAME[target]} "
                           f"and nothing else: no answers, no comments, no greetings.")


class Stream:
    """Receives everything the live session sends, with arrival times, in the background.

    The translate models interpret SIMULTANEOUSLY: translated speech can start before the speaker finishes, and
    the output audio is one continuous real-time stream (silence included) with no "turn complete" signal. So the
    times are taken from the audio itself: a 0.25 s output chunk counts as speech when it is louder than -45 dBFS.
    """

    def __init__(self, session):
        self.session, self.events = session, []   # (time, kind, value); kind: in / out / audio / done
        self.task = asyncio.create_task(self._run())

    async def _run(self):
        while True:  # receive() ends after each model turn on turn-based models, so keep calling it
            async for msg in self.session.receive():
                sc, now = msg.server_content, time.perf_counter()
                if not sc:
                    continue
                if sc.input_transcription and sc.input_transcription.text:
                    self.events.append((now, "in", sc.input_transcription.text))
                if sc.output_transcription and sc.output_transcription.text:
                    self.events.append((now, "out", sc.output_transcription.text))
                for part in (sc.model_turn.parts or []) if sc.model_turn else []:
                    if part.inline_data and part.inline_data.data:
                        self.events.append((now, "audio", part.inline_data.data))
                if sc.turn_complete:
                    self.events.append((now, "done", None))

    def since(self, t: float) -> list:
        return [e for e in self.events if e[0] >= t]


def voiced(chunk: bytes) -> bool:
    x = np.frombuffer(chunk[: len(chunk) // 2 * 2], "<i2").astype(np.float32) / 32768
    return len(x) > 0 and 20 * np.log10(np.sqrt((x ** 2).mean()) + 1e-9) > -45


async def one_sentence(session, stream: Stream, audio: np.ndarray) -> dict:
    """Streams one sentence at real-time speed, then silence until the translated speech has stopped.

    start = first translated speech heard - end of the source speech (negative: it began before the speaker finished)
    end   = last translated speech heard  - end of the source speech (when the wearer has heard the whole translation)
    Playback is simulated: audio chunks are played in arrival order, each starting when it arrives or when the
    previous chunk has finished, whichever is later (like a phone playing the stream).
    """
    pcm = (np.clip(audio, -1, 1) * 32767).astype("<i2").tobytes()
    step = int(RATE * CHUNK_S) * 2
    blob = lambda b: types.Blob(data=b, mime_type=f"audio/pcm;rate={RATE}")
    t0 = time.perf_counter()
    for n, i in enumerate(range(0, len(pcm), step), 1):
        await session.send_realtime_input(audio=blob(pcm[i:i + step]))
        await asyncio.sleep(max(0.0, t0 + n * CHUNK_S - time.perf_counter()))
    speech_end = time.perf_counter()
    while True:  # silence until 2 s after the last translated text/speech (or a hard limit)
        await session.send_realtime_input(audio=blob(bytes(step)))
        await asyncio.sleep(CHUNK_S)
        now = time.perf_counter()
        ev = stream.since(t0)
        last = max([e[0] for e in ev if e[1] == "out" or (e[1] == "audio" and voiced(e[2]))], default=None)
        if (last and now - max(last, speech_end) > 2.0) or now - speech_end > TIMEOUT_S:
            break
    ev = stream.since(t0)
    play_at, heard, out_audio = 0.0, [], b""
    for t, kind, val in ev:
        if kind != "audio":
            continue
        start = max(t, play_at)
        play_at = start + len(val) / 2 / OUT_RATE
        out_audio += val
        if voiced(val):
            heard.append((start, play_at))
    if not heard:
        raise RuntimeError("no translated speech returned")
    return {"start": heard[0][0] - speech_end, "end": heard[-1][1] - speech_end,
            "in": "".join(v for _, k, v in ev if k == "in").strip(),
            "out": "".join(v for _, k, v in ev if k == "out").strip(), "audio": out_audio}


async def run(manifest: Path, model: str, limit: int | None) -> None:
    # api_version must be given: the library's default live address returns HTTP 404 (checked 2026-12-02)
    client = genai.Client(api_key=load_key("GEMINI_API_KEY"), http_options={"api_version": "v1beta"})
    items = sentences(manifest)
    if limit:
        keep = {}
        for it in items:  # first `limit` sentences of every recording
            keep.setdefault(it["id"], [])
            if len(keep[it["id"]]) < limit:
                keep[it["id"]].append(it)
        items = [it for v in keep.values() for it in v]
    out = OUT / f"{manifest.stem}__{safe(model)}.csv"
    adir = OUT / f"{manifest.stem}__{safe(model)}_audio"
    adir.mkdir(parents=True, exist_ok=True)
    rows = []
    print(f"{model}: {len(items)} sentences (one live session per recording)", flush=True)
    by_rec = {}
    for it in items:
        by_rec.setdefault(it["id"], []).append(it)
    for rec, its in by_rec.items():
        target = OTHER[its[0]["language"]]
        try:
            # one open session per recording, like one conversation; connecting is not part of the delay
            async with client.aio.live.connect(model=model, config=config(model, target)) as session:
                stream = Stream(session)
                for it in its:
                    row = {"model": model, "id": rec, "language": it["language"], "sentence": it["sentence"],
                           "audio_s": f"{len(it['audio']) / RATE:.2f}", "reference_source": it["text"],
                           "reference_target": it["ref_tr"], "start_s": "", "end_s": "", "input_transcript": "",
                           "output_transcript": "", "out_audio_s": "", "error": ""}
                    try:
                        r = await one_sentence(session, stream, it["audio"])
                        with wave.open(str(adir / f"{rec}_{it['sentence']:02d}.wav"), "wb") as w:
                            w.setnchannels(1), w.setsampwidth(2), w.setframerate(OUT_RATE), w.writeframes(r["audio"])
                        row.update(start_s=f"{r['start']:.3f}", end_s=f"{r['end']:.3f}", input_transcript=r["in"],
                                   output_transcript=r["out"], out_audio_s=f"{len(r['audio']) / 2 / OUT_RATE:.2f}")
                        shown = f"start {r['start']:5.2f}s  end {r['end']:5.2f}s  {r['out'][:60]!r}"
                    except Exception as e:  # keep going; the failure is saved and reported
                        row["error"] = f"{type(e).__name__}: {str(e)[:200]}"
                        shown = f"FAILED {row['error'][:90]}"
                    rows.append(row)
                    print(f"  {rec[-13:]} {it['sentence']:2d}  {shown}", flush=True)
                    write_rows(out, FIELDS, rows)
                stream.task.cancel()
        except Exception as e:
            print(f"  {rec}: session failed: {type(e).__name__}: {str(e)[:300]}", flush=True)
            for it in its[len([r for r in rows if r['id'] == rec]):]:
                rows.append({"model": model, "id": rec, "language": it["language"], "sentence": it["sentence"],
                             "audio_s": f"{len(it['audio']) / RATE:.2f}", "reference_source": it["text"],
                             "reference_target": it["ref_tr"], "error": f"session: {type(e).__name__}: {str(e)[:200]}"})
            write_rows(out, FIELDS, rows)
    summary(manifest)


def summary(manifest: Path) -> None:
    print("\n=== LIVE SPEECH-TO-SPEECH (seconds after the speaker stops; median unless marked) ===")
    print(f"{'model':40s} {'dir':7s} {'n':>3s} {'start':>6s} {'end':>6s} {'p90end':>6s} {'maxend':>6s}  heard (WER/CER)   said (chrF/BLEU)")
    for path in sorted(OUT.glob(f"{manifest.stem}__*.csv")):
        rows = list(csv.DictReader(path.open(encoding="utf-8")))
        for lang in ("en", "az"):
            g = [r for r in rows if r["language"] == lang]
            ok = [r for r in g if not r["error"]]
            if not g:
                continue
            label = f"{lang}->{OTHER[lang]}"
            if not ok:
                print(f"{g[0]['model']:40s} {label:7s}   0  all {len(g)} failed: {g[0]['error'][:80]}")
                continue
            start = statistics.median(float(r["start_s"]) for r in ok)
            d = sorted(float(r["end_s"]) for r in ok)
            p90 = d[min(len(d) - 1, int(round(0.9 * (len(d) - 1))))]
            ref = [normalize(r["reference_source"], lang) or "-" for r in ok]
            hyp = [normalize(r["input_transcript"], lang) for r in ok]
            heard = f"{jiwer.wer(ref, hyp):.3f}/{jiwer.cer(ref, hyp):.3f}"
            outs, refs = [r["output_transcript"] for r in ok], [[r["reference_target"] for r in ok]]
            said = f"{sacrebleu.corpus_chrf(outs, refs).score:5.1f}/{sacrebleu.corpus_bleu(outs, refs).score:5.1f}"
            failed = len(g) - len(ok)
            print(f"{ok[0]['model']:40s} {label:7s} {len(ok):3d} {start:6.2f} {statistics.median(d):6.2f} {p90:6.2f} "
                  f"{d[-1]:6.2f}  {heard:17s} {said}" + (f"   ({failed} failed)" if failed else ""))
    print("  start < 0: translated speech began before the speaker finished. end = whole translation heard.\n"
          "  'heard' = what the model understood vs the script; 'said' = its own transcript of its speech vs the other script.")


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--manifest", required=True, type=Path)
    p.add_argument("--model", default="gemini-3.5-live-translate-preview")
    p.add_argument("--limit", type=int, help="only the first N sentences of each recording (quick test)")
    p.add_argument("--summary", action="store_true")
    a = p.parse_args()
    if a.summary:
        summary(a.manifest)
        return
    asyncio.run(run(a.manifest, a.model, a.limit))


if __name__ == "__main__":
    main()
