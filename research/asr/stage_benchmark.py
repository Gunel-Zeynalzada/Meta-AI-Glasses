"""Tests several models on each stage of the cascade separately: speech-to-text, translation, text-to-speech.

Each stage gets the SAME input for every model, so the models are compared fairly:
    stt  input: each sentence's audio (cut with sentences.json from find_sentences.py)
         error: WER / CER against the script sentence
    mt   input: the script sentence (a perfect transcript), so speech-to-text mistakes do not count here
         error: BLEU / chrF against the other-language script
    tts  input: the translations made by one translation model (--mt-source), as the cascade would speak them
         error: the speech is transcribed back (--check-model) and compared with the text it was given
                (WER / CER: how understandable the voice is)
Latency is measured per sentence, one request at a time. Rate-limit waits (429) are counted in the time, but
the number of attempts is saved, so the summary also gives the median without retried sentences.

Model names:
    gemini-...            Google AI Studio (GEMINI_API_KEY); for tts use the *-tts models
    openrouter:<model>    OpenRouter (OPENROUTER_API_KEY), that one model only, no fallbacks
    whisper:<size>        local faster-whisper on this computer's CPU (stt only)

Examples:
    python stage_benchmark.py --manifest manifests/partner2.csv --stage stt --models gemini-3.1-flash-lite whisper:small
    python stage_benchmark.py --manifest manifests/partner2.csv --stage mt --models gemini-3.5-flash-lite openrouter:baidu/ernie-5.5-flash-preview:free
    python stage_benchmark.py --manifest manifests/partner2.csv --stage tts --models gemini-3.8-flash-tts --mt-source gemini-3.1-flash-lite
    python stage_benchmark.py --manifest manifests/partner2.csv --summary

Outputs (results/stages/): <manifest>__<stage>.csv, one row per sentence and model (re-running a model replaces
its rows); text-to-speech audio is saved in results/stages/tts_audio/<model>/ so it can be listened to.
"""

import argparse
import base64
import csv
import io
import json
import statistics
import sys
import time
import urllib.error
import urllib.request
import wave
from collections import defaultdict
from pathlib import Path

import jiwer
import numpy as np
import sacrebleu
from openai import APIStatusError, OpenAI

from common import ASR_DIR, normalize, read_manifest, write_rows
from openai_pipeline import LANG_NAME, OTHER, RATE, SCRIPTS, split_sentences, wav_bytes
from router_pipeline import PROVIDERS, load_key, read_wav

OUT = ASR_DIR / "results" / "stages"
FIELDS = ["stage", "model", "id", "language", "sentence", "audio_s", "first_s", "total_s", "attempts",
          "input", "output", "reference", "out_audio_s", "error"]
RETRY = (429, 500, 502, 503, 504)
GEMINI_TTS = "https://generativelanguage.googleapis.com/v1beta/models/{m}:{op}"


def gemini_effort(model: str) -> str | None:
    # 3.5 models reject "none" (HTTP 400); "low" was as fast in tests (checked 2026-12-01)
    # Gemma models have no reasoning setting and reject the field (HTTP 400, checked 2026-12-02)
    if model.startswith("gemma"):
        return None
    return "low" if "3.5" in model else "none"


def gemini_extra(model: str) -> dict:
    effort = gemini_effort(model)
    return {"reasoning_effort": effort} if effort else {}


class Clients:
    def __init__(self):
        self._c, self._whisper = {}, {}

    def get(self, provider: str) -> OpenAI:
        if provider not in self._c:
            p = PROVIDERS[provider]
            key = load_key(p["key"])
            if not key:
                raise SystemExit(f"No {p['key']} in research/asr/.env")
            self._c[provider] = OpenAI(base_url=p["base_url"], api_key=key, timeout=120, max_retries=0)
        return self._c[provider]

    def whisper(self, size: str):
        if size not in self._whisper:
            from faster_whisper import WhisperModel
            print(f"  loading whisper {size} (not timed)...", flush=True)
            self._whisper[size] = WhisperModel(size, device="cpu", compute_type="int8")
        return self._whisper[size]


def retried(call, wait: float, tries: int = 4):
    """Runs call(); waits and retries on 429 / 5xx. Returns (result, attempts)."""
    for attempt in range(1, tries + 1):
        try:
            return call(), attempt
        except APIStatusError as e:
            code = e.status_code
            if code not in RETRY or attempt == tries:
                raise
        except urllib.error.HTTPError as e:
            code = e.code
            if code not in RETRY or attempt == tries:
                raise RuntimeError(f"HTTP {code}: {e.read()[:300].decode(errors='replace')}") from None
        print(f"      ({code}, attempt {attempt}; waiting {wait * attempt:.0f} s)", flush=True)
        time.sleep(wait * attempt)
    raise RuntimeError("unreachable")


# ---------- stages ----------

def stt(cl: Clients, model: str, audio: np.ndarray, lang: str, wait: float) -> dict:
    if model.startswith("whisper:"):
        w = cl.whisper(model.split(":", 1)[1])
        t = time.perf_counter()
        segs, _ = w.transcribe(audio, language=lang, beam_size=5, vad_filter=True, condition_on_previous_text=False)
        text = " ".join(s.text.strip() for s in segs)
        dt = time.perf_counter() - t
        return {"output": text, "first_s": dt, "total_s": dt, "attempts": 1}
    provider, name = ("openrouter", model.split(":", 1)[1]) if model.startswith("openrouter:") else ("gemini", model)
    extra = gemini_extra(name) if provider == "gemini" else {"reasoning": {"enabled": False}}
    content = [
        {"type": "text", "text": f"The speech is in {LANG_NAME[lang]}. Transcribe this speech exactly as spoken, in its "
                                 "original language and script. Reply with the transcript only: no translation, no notes, no quotes."},
        {"type": "input_audio", "input_audio": {"data": base64.b64encode(wav_bytes(audio)).decode(), "format": "wav"}},
    ]
    t = time.perf_counter()
    resp, attempts = retried(lambda: cl.get(provider).chat.completions.create(
        model=name, messages=[{"role": "user", "content": content}], temperature=0, max_tokens=400, extra_body=extra), wait)
    dt = time.perf_counter() - t
    return {"output": (resp.choices[0].message.content or "").strip(), "first_s": dt, "total_s": dt, "attempts": attempts}


def mt(cl: Clients, model: str, text: str, lang: str, wait: float) -> dict:
    provider, name = ("openrouter", model.split(":", 1)[1]) if model.startswith("openrouter:") else ("gemini", model)
    extra = gemini_extra(name) if provider == "gemini" else {"reasoning": {"exclude": True}}
    messages = [
        {"role": "system", "content": f"You translate spoken {LANG_NAME[lang]} into {LANG_NAME[OTHER[lang]]} for a live "
                                      f"conversation. Reply with the {LANG_NAME[OTHER[lang]]} translation only, nothing else: no notes, no quotes."},
        {"role": "user", "content": text},
    ]
    t = time.perf_counter()

    def call():
        first, parts = None, []
        for chunk in cl.get(provider).chat.completions.create(model=name, messages=messages, temperature=0, stream=True,
                                                              max_tokens=600, extra_body=extra):
            delta = chunk.choices[0].delta.content if chunk.choices else None
            if delta:
                first = first if first is not None else time.perf_counter() - t
                parts.append(delta)
        return first, "".join(parts).strip()

    (first, out), attempts = retried(call, wait)
    total = time.perf_counter() - t
    return {"output": out, "first_s": first if first is not None else total, "total_s": total, "attempts": attempts}


def pcm_from(mime: str, data: bytes) -> tuple[bytes, int]:
    """Gemini TTS returns raw 16-bit PCM (audio/L16;rate=24000) or a WAV file, depending on the model."""
    if "wav" in mime.lower():
        with wave.open(io.BytesIO(data)) as w:
            return w.readframes(w.getnframes()), w.getframerate()
    rate = 24000
    for part in mime.split(";"):
        if part.strip().lower().startswith("rate="):
            rate = int(part.split("=")[1])
    return data, rate


def tts(model: str, text: str, wait: float) -> dict:
    """Streams speech from a Gemini TTS model; first_s = first audio chunk, total_s = whole sentence."""
    key = load_key("GEMINI_API_KEY")
    body = json.dumps({"contents": [{"parts": [{"text": text}]}],
                       "generationConfig": {"responseModalities": ["AUDIO"], "speechConfig": {
                           "voiceConfig": {"prebuiltVoiceConfig": {"voiceName": "Kore"}}}}}).encode()
    headers = {"x-goog-api-key": key, "Content-Type": "application/json"}
    t = time.perf_counter()

    def call():
        req = urllib.request.Request(GEMINI_TTS.format(m=model, op="streamGenerateContent?alt=sse"), data=body, headers=headers)
        first, pcm, rate = None, b"", 24000
        with urllib.request.urlopen(req, timeout=180) as r:
            for line in r:
                line = line.decode("utf-8").strip()
                if not line.startswith("data:"):
                    continue
                for part in json.loads(line[5:]).get("candidates", [{}])[0].get("content", {}).get("parts", []):
                    if "inlineData" in part:
                        first = first if first is not None else time.perf_counter() - t
                        chunk, rate = pcm_from(part["inlineData"]["mimeType"], base64.b64decode(part["inlineData"]["data"]))
                        pcm += chunk
        return first, pcm, rate

    (first, pcm, rate), attempts = retried(call, wait)
    total = time.perf_counter() - t
    if not pcm:
        raise RuntimeError("no audio returned")
    return {"first_s": first, "total_s": total, "attempts": attempts, "pcm": pcm, "rate": rate}


def to_16k(pcm: bytes, rate: int) -> np.ndarray:
    x = np.frombuffer(pcm[: len(pcm) // 2 * 2], "<i2").astype(np.float32) / 32768
    if rate == RATE:
        return x
    n = int(len(x) * RATE / rate)
    return np.interp(np.linspace(0, len(x) - 1, n), np.arange(len(x)), x).astype(np.float32)


# ---------- data ----------

def sentences(manifest: Path, need_audio: bool = True) -> list[dict]:
    """One item per script sentence: id, language, number, audio piece, script text, reference translation.
    need_audio=False (translation stage) skips the audio, so sentences.json is not needed."""
    scripts = {k: [l.strip() for l in v.read_text(encoding="utf-8").splitlines() if l.strip()] for k, v in SCRIPTS.items()}
    items = []
    for r in read_manifest(manifest):
        lang, refs = r["language"], split_sentences(r["reference"])
        if len(refs) != len(scripts[lang]):
            raise SystemExit(f"{r['id']}: reference has {len(refs)} sentences, script has {len(scripts[lang])}")
        pieces = [np.zeros(0, np.float32)] * len(refs)
        if need_audio:
            saved = Path(r["audio_path"]).with_name("sentences.json")
            if not saved.exists():
                raise SystemExit(f"{r['id']}: no sentences.json; run find_sentences.py --manifest {manifest} first")
            bounds = json.loads(saved.read_text(encoding="utf-8"))["sentences"]
            if len(bounds) != len(refs):
                raise SystemExit(f"{r['id']}: sentences.json has {len(bounds)} sentences, script has {len(refs)}")
            audio = read_wav(r["audio_path"])
            pieces = [audio[int(b["start"] * RATE): int(b["end"] * RATE)] for b in bounds]
        for i, (piece, ref) in enumerate(zip(pieces, refs)):
            items.append({"id": r["id"], "language": lang, "sentence": i + 1, "text": ref, "audio": piece,
                          "ref_tr": scripts[OTHER[lang]][i]})
    return items


def load(path: Path) -> list[dict]:
    return list(csv.DictReader(path.open(encoding="utf-8"))) if path.exists() else []


def safe(m: str) -> str:
    return m.replace("/", "_").replace(":", "-")


# ---------- summary ----------

def med(vals):
    return f"{statistics.median(vals):5.2f}" if vals else "   - "


def summary(manifest: Path) -> None:
    for stage, title in [("stt", "SPEECH-TO-TEXT (error: WER / CER vs script; lower is better)"),
                         ("mt", "TRANSLATION of the script text (error: chrF / BLEU vs other script; higher is better)"),
                         ("tts", "TEXT-TO-SPEECH (error: WER / CER when the speech is transcribed back; lower is better)")]:
        rows = load(OUT / f"{manifest.stem}__{stage}.csv")
        if not rows:
            continue
        print(f"\n=== {title} ===")
        print(f"{'model':48s} {'lang':5s} {'n':>3s} {'first':>6s} {'total':>6s} {'total*':>6s}  error")
        groups = defaultdict(list)
        for r in rows:
            groups[(r["model"], r["language"])].append(r)
        for (model, lang), g in sorted(groups.items(), key=lambda kv: (kv[0][1], kv[0][0])):
            ok = [r for r in g if not r["error"]]
            clean = [float(r["total_s"]) for r in ok if r["attempts"] == "1"]
            first = [float(r["first_s"]) for r in ok]
            total = [float(r["total_s"]) for r in ok]
            if stage == "mt":
                tgt = OTHER[lang]
                hyp, ref = [r["output"] for r in ok], [[r["reference"] for r in ok]]
                err = f"chrF {sacrebleu.corpus_chrf(hyp, ref).score:5.1f}  BLEU {sacrebleu.corpus_bleu(hyp, ref).score:5.1f}" if ok else "-"
                label = f"{lang}->{tgt}"
            else:
                el = lang if stage == "stt" else OTHER[lang]  # tts speaks the target language
                ref = [normalize(r["reference"], el) or "-" for r in ok]
                hyp = [normalize(r["output"], el) for r in ok]
                err = f"WER {jiwer.wer(ref, hyp):.3f}  CER {jiwer.cer(ref, hyp):.3f}" if ok else "-"
                label = el if stage == "stt" else f"{el}"
            failed = len(g) - len(ok)
            print(f"{model:48s} {label:5s} {len(ok):3d} {med(first):>6s} {med(total):>6s} {med(clean):>6s}  {err}"
                  + (f"   ({failed} failed)" if failed else ""))
        print("  first = first word / first audio (median s); total = whole sentence (median s); "
              "total* = median without rate-limit retries")


# ---------- main ----------

def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--manifest", required=True, type=Path)
    p.add_argument("--stage", choices=["stt", "mt", "tts"])
    p.add_argument("--models", nargs="+", default=[])
    p.add_argument("--mt-source", help="tts: speak the translations made by this translation model")
    p.add_argument("--check-model", default="gemini-3.1-flash-lite", help="tts: model that transcribes the speech back")
    p.add_argument("--retry-wait", type=float, default=15.0)
    p.add_argument("--pause", type=float, default=0.0, help="seconds to wait between requests (free-tier limits)")
    p.add_argument("--redo-failed", action="store_true", help="only redo these models' failed sentences, keep the rest")
    p.add_argument("--summary", action="store_true")
    a = p.parse_args()
    if a.summary:
        summary(a.manifest)
        return
    if not a.stage or not a.models:
        p.error("--stage and --models are required (or --summary)")

    items = sentences(a.manifest, need_audio=a.stage != "mt")
    out = OUT / f"{a.manifest.stem}__{a.stage}.csv"
    old = load(out)
    keep = [r for r in old if r["model"] not in a.models or (a.redo_failed and not r["error"])]
    if a.redo_failed:
        done = {(r["model"], r["id"], r["sentence"]) for r in keep}
    cl = Clients()
    new = []

    tr_text = {}
    if a.stage == "tts":
        if not a.mt_source:
            p.error("--mt-source is required for tts")
        tr_text = {(r["id"], r["sentence"]): r["output"] for r in load(OUT / f"{a.manifest.stem}__mt.csv")
                   if r["model"] == a.mt_source and not r["error"]}
        if len(tr_text) != len(items):
            raise SystemExit(f"run --stage mt --models {a.mt_source} first ({len(tr_text)}/{len(items)} translations found)")

    print(f"{a.stage}: {len(items)} sentences x {len(a.models)} models", flush=True)
    for it in items:  # sentences outside, models inside: each model gets at most one request per round
        for model in a.models:
            if a.redo_failed and (model, it["id"], str(it["sentence"])) in done:
                continue
            row = {"stage": a.stage, "model": model, "id": it["id"], "language": it["language"], "sentence": it["sentence"],
                   "audio_s": f"{len(it['audio']) / RATE:.2f}", "first_s": "", "total_s": "", "attempts": "",
                   "input": "", "output": "", "reference": "", "out_audio_s": "", "error": ""}
            try:
                if a.stage == "stt":
                    r = stt(cl, model, it["audio"], it["language"], a.retry_wait)
                    row.update(input="(audio)", reference=it["text"])
                elif a.stage == "mt":
                    r = mt(cl, model, it["text"], it["language"], a.retry_wait)
                    row.update(input=it["text"], reference=it["ref_tr"])
                else:
                    text = tr_text[(it["id"], str(it["sentence"]))]
                    r = tts(model, text, a.retry_wait)
                    d = OUT / "tts_audio" / safe(model)
                    d.mkdir(parents=True, exist_ok=True)
                    with wave.open(str(d / f"{it['id']}_{it['sentence']:02d}.wav"), "wb") as w:
                        w.setnchannels(1), w.setsampwidth(2), w.setframerate(r["rate"]), w.writeframes(r["pcm"])
                    speech = to_16k(r["pcm"], r["rate"])
                    back = stt(cl, a.check_model, speech, OTHER[it["language"]], a.retry_wait)
                    r["output"] = back["output"]
                    row.update(input=text, reference=text, out_audio_s=f"{len(speech) / RATE:.2f}")
                row.update(first_s=f"{r['first_s']:.3f}", total_s=f"{r['total_s']:.3f}", attempts=r["attempts"], output=r["output"])
                shown = f"{r['output'][:60]!r}"
            except Exception as e:  # keep going; the failure is saved and reported
                row["error"] = f"{type(e).__name__}: {str(e)[:200]}"
                shown = f"FAILED {row['error'][:90]}"
            new.append(row)
            print(f"  {it['id'][-13:]} {it['sentence']:2d} {model:40s} {row['total_s'] or '-':>7s}s  {shown}", flush=True)
            write_rows(out, FIELDS, keep + new)  # rewritten each time: a stopped run keeps its results
            if a.pause:
                time.sleep(a.pause)
    summary(a.manifest)


if __name__ == "__main__":
    main()
