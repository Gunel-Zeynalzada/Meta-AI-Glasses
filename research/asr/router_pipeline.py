"""Speech-to-text + translation through a routing API (OpenRouter or OmniRoute), timed step by step.

Same cascade and sentence cuts as openai_pipeline.py, but both steps go through one
OpenAI-compatible router instead of OpenAI (no local Whisper model):
    1. speech-to-text  audio-capable LLM via the router (the sentence's audio sent as input_audio)
    2. translation     LLM via the router, streamed                                -> target text
                       (OpenRouter: https://openrouter.ai/api/v1,
                        OmniRoute:  http://localhost:20128/v1 by default)
The two steps stay separate calls, as in the paper's cascade TTS(MT(ASR(s))), so the transcript in
between is kept and scored.
Text-to-speech is NOT included (no free TTS through these routers), so the delay below is
speech-to-text + translation only, i.e. the time until the translated TEXT is ready.

OpenRouter note (checked 2026-12-01): the only free model that accepts audio is
nvidia/nemotron-3-nano-omni-30b-a3b-reasoning:free, and OpenRouter refuses ANY audio input
(HTTP 402) unless the account balance is at least $0.50, even for free models. Paid audio models
(e.g. google/gemini-3.1-flash-lite) cost well under one cent for these recordings.
--asr-model reference skips speech-to-text and translates the script text (a perfect transcript):
that measures translation alone and needs no balance.

API key (once): put one line in research/asr/.env (never commit it):
    OPENROUTER_API_KEY=sk-or-...      (free account at openrouter.ai, no credit card needed)
    OMNIROUTE_API_KEY=...             (only if your OmniRoute server requires a key)
    GEMINI_API_KEY=...                (--provider gemini; free at aistudio.google.com/apikey)
Environment variables of the same names also work.

Examples:
    python router_pipeline.py --provider openrouter --list-models          # free models right now
    python router_pipeline.py --manifest manifests/glasses.csv              # OpenRouter, defaults
    python router_pipeline.py --manifest manifests/glasses.csv --provider omniroute --mt-model <model>
    python router_pipeline.py --manifest manifests/glasses.csv --limit 1    # quick test

Delay measured per sentence (what the wearer waits after the speaker stops talking):
    delay = speech-to-text time + translation time (until the whole translation has arrived)
It includes the internet round trip for translation. It does NOT include getting the audio from the
glasses to the phone, detecting that the sentence ended, or speaking the translation (TTS).
Free tiers are rate limited (OpenRouter: ~20 requests/minute, 50/day without credit). A request that
is refused with 429 is retried after a wait; that wait is counted in the delay, and the number of
attempts is saved, so slow sentences can be told apart from rate-limit waits.

Outputs (in results/router/):
    <manifest>__<provider>__<asr model>__sentences.csv   per sentence: texts, step times, model used
    <manifest>__<provider>__<asr model>__runs.csv         per recording: whole-recording wall time
Then prints the delay per step, the whole run time, and BLEU/chrF against the other-language script.
"""

import argparse
import base64
import json
import os
import statistics
import sys
import time
from collections import defaultdict
from pathlib import Path

import jiwer
import numpy as np
import sacrebleu
from openai import APIStatusError, OpenAI

from common import ASR_DIR, normalize, read_manifest, write_rows
from openai_pipeline import (LANG_NAME, OTHER, RATE, SCRIPTS, cut_into_sentences, normalize_line,
                             split_sentences, wav_bytes)

PROVIDERS = {
    "openrouter": {"base_url": "https://openrouter.ai/api/v1", "key": "OPENROUTER_API_KEY", "key_required": True,
                   # checked 2026-12-01 on openrouter.ai/api/v1/models; free models change often
                   "model": "google/gemma-4-31b-it:free",
                   "fallbacks": ["google/gemma-4-26b-a4b-it:free", "openrouter/free"],
                   "asr_model": "nvidia/nemotron-3-nano-omni-30b-a3b-reasoning:free"},
    "omniroute": {"base_url": "http://localhost:20128/v1", "key": "OMNIROUTE_API_KEY", "key_required": False,
                  "model": None, "fallbacks": [], "asr_model": None},
    # Google AI Studio directly (free key at aistudio.google.com/apikey); OpenAI-compatible endpoint,
    # accepts input_audio. Free tier: a few requests/minute and a daily cap per model.
    "gemini": {"base_url": "https://generativelanguage.googleapis.com/v1beta/openai/", "key": "GEMINI_API_KEY",
               # checked 2026-12-01: gemini-2.5-flash is still listed but answers 404 (retired)
               "key_required": True, "model": "gemini-3.5-flash", "fallbacks": [], "asr_model": "gemini-3.5-flash"},
}
RETRY_CODES = (429, 500, 502, 503, 504)

SENTENCE_FIELDS = [
    "id", "sentence", "source", "condition", "language", "target_language", "audio_s",
    "asr_s", "asr_attempts", "mt_first_token_s", "mt_s", "mt_attempts", "delay_s",
    "reference", "transcript", "translation", "reference_translation",
    "asr_model", "asr_model_used", "provider", "mt_model_requested", "mt_model_used",
]
RUN_FIELDS = ["id", "language", "target_language", "audio_s", "sentences", "asr_total_s", "mt_total_s",
              "wall_s", "realtime_factor", "provider", "mt_model_requested", "asr_model"]


def load_key(name: str) -> str | None:
    if os.environ.get(name):
        return os.environ[name]
    env = ASR_DIR / ".env"
    if env.exists():
        for line in env.read_text(encoding="utf-8-sig").splitlines():
            k, _, v = line.partition("=")
            if k.strip() == name and v.strip():
                return v.strip().strip('"').strip("'")
    return None


def read_wav(path: str) -> np.ndarray:
    """Reads a 16 kHz WAV (16-bit PCM or 32-bit float, any channel count) as mono float32 in [-1, 1]."""
    data = Path(path).read_bytes()
    pos, fmt, ch, rate, bits, pcm = 12, None, 1, 0, 16, None
    while pos + 8 <= len(data):
        cid, size = data[pos:pos + 4], int.from_bytes(data[pos + 4:pos + 8], "little")
        body = data[pos + 8:pos + 8 + size]
        if cid == b"fmt ":
            fmt, ch = int.from_bytes(body[0:2], "little"), int.from_bytes(body[2:4], "little")
            rate, bits = int.from_bytes(body[4:8], "little"), int.from_bytes(body[14:16], "little")
            if fmt == 0xFFFE:  # WAVE_FORMAT_EXTENSIBLE: real format is in the sub-format GUID
                fmt = int.from_bytes(body[24:26], "little")
        elif cid == b"data":
            pcm = body
        pos += 8 + size + (size & 1)
    if pcm is None or rate != RATE:
        raise SystemExit(f"{path}: expected a {RATE} Hz WAV file (got {rate} Hz)")
    if fmt == 1 and bits == 16:
        x = np.frombuffer(pcm[: len(pcm) // 2 * 2], "<i2").astype(np.float32) / 32768
    elif fmt == 3 and bits == 32:
        x = np.frombuffer(pcm[: len(pcm) // 4 * 4], "<f4").astype(np.float32)
    else:
        raise SystemExit(f"{path}: unsupported WAV format {fmt} / {bits} bit")
    return x.reshape(-1, ch).mean(axis=1) if ch > 1 else x


def with_retries(a, call):
    """Runs call(); on 429 / 5xx waits and tries again. Returns (result, attempts)."""
    for attempt in range(1, a.max_attempts + 1):
        try:
            return call(), attempt
        except APIStatusError as e:
            if e.status_code not in RETRY_CODES or attempt == a.max_attempts:
                raise
            wait = a.retry_wait * attempt
            print(f"      ({e.status_code} from router, attempt {attempt}; waiting {wait:.0f} s)", flush=True)
            time.sleep(wait)
    raise RuntimeError("unreachable")


def transcribe(client: OpenAI, a, audio: np.ndarray, lang: str) -> dict:
    """Sends one sentence's audio to an audio-capable model. Retry waits are part of the measured time."""
    hint = f"The speech is in {LANG_NAME[lang]}. " if a.language == "given" else ""
    content = [
        {"type": "text", "text": (
            f"{hint}Transcribe this speech exactly as spoken, in its original language and script. "
            "Reply with the transcript only: no translation, no notes, no quotes.")},
        {"type": "input_audio", "input_audio": {"data": base64.b64encode(wav_bytes(audio)).decode(), "format": "wav"}},
    ]
    extra = {"reasoning": {"enabled": False}} if a.provider == "openrouter" else {}
    if a.provider == "gemini" and a.reasoning_effort:
        extra["reasoning_effort"] = a.reasoning_effort
    start = time.perf_counter()
    try:
        resp, attempts = with_retries(a, lambda: client.chat.completions.create(
            model=a.asr_model, messages=[{"role": "user", "content": content}], temperature=0,
            max_tokens=a.max_tokens, extra_body=extra or None,
        ))
    except APIStatusError as e:
        if e.status_code == 402:
            raise SystemExit(
                f"The router refused the audio (402): {e.message}\n"
                "OpenRouter needs at least $0.50 account balance for any audio input, even for free models. "
                "Add credit at openrouter.ai/settings/credits, use OmniRoute (--provider omniroute), "
                "or measure translation alone with --asr-model reference.")
        raise
    return {"text": (resp.choices[0].message.content or "").strip(), "s": time.perf_counter() - start,
            "attempts": attempts, "model_used": resp.model or a.asr_model}


def translate(client: OpenAI, a, text: str, lang: str) -> dict:
    """Streams one translation. Retries on 429 / 5xx; the waits are part of the measured time."""
    target = OTHER[lang]
    messages = [
        {"role": "system", "content": (
            f"You translate spoken {LANG_NAME[lang]} into {LANG_NAME[target]} for a live conversation. "
            f"Reply with the {LANG_NAME[target]} translation only, nothing else: no notes, no quotes."
        )},
        {"role": "user", "content": text or "."},
    ]
    extra = {}
    if a.provider == "openrouter" and a.fallback_models:
        extra["models"] = [a.mt_model, *a.fallback_models]  # OpenRouter tries these in order
    if a.provider == "openrouter":
        extra["reasoning"] = {"exclude": True}  # do not stream hidden reasoning text back
    if a.provider == "gemini" and a.reasoning_effort:
        extra["reasoning_effort"] = a.reasoning_effort  # thinking adds delay before the first word

    start = time.perf_counter()
    for attempt in range(1, a.max_attempts + 1):
        first, parts, used = None, [], a.mt_model
        try:
            stream = client.chat.completions.create(
                model=a.mt_model, messages=messages, temperature=0, stream=True,
                max_tokens=a.max_tokens, extra_body=extra or None,
            )
            for chunk in stream:
                used = chunk.model or used
                delta = chunk.choices[0].delta.content if chunk.choices else None
                if delta:
                    if first is None:
                        first = time.perf_counter() - start
                    parts.append(delta)
            total = time.perf_counter() - start
            return {"translation": "".join(parts).strip(), "first_s": first or total, "total_s": total,
                    "attempts": attempt, "model_used": used}
        except APIStatusError as e:
            if e.status_code not in (429, 500, 502, 503, 504) or attempt == a.max_attempts:
                raise
            wait = a.retry_wait * attempt
            print(f"      ({e.status_code} from router, attempt {attempt}; waiting {wait:.0f} s)", flush=True)
            time.sleep(wait)
    raise RuntimeError("unreachable")


def stats(vals: list[float]) -> str:
    vals = sorted(vals)
    p90 = vals[min(len(vals) - 1, int(round(0.9 * (len(vals) - 1))))]
    return f"median {statistics.median(vals):5.2f} s   mean {statistics.mean(vals):5.2f} s   90% {p90:5.2f} s   max {vals[-1]:5.2f} s"


def summarise(sentences: list[dict], runs: list[dict], run_wall: float) -> None:
    print("\n=== Delay per sentence: speech-to-text + translation (no TTS) ===")
    groups = defaultdict(list)
    for s in sentences:
        groups[f"{s['language']}->{s['target_language']}"].append(s)
        groups["all"].append(s)
    for name, rows in sorted(groups.items()):
        print(f"\n{name}  ({len(rows)} sentences)")
        for field, label in [("asr_s", "speech-to-text"), ("mt_first_token_s", "first word"),
                             ("mt_s", "translation"), ("delay_s", "TOTAL DELAY")]:
            print(f"  {label:15s} {stats([float(r[field]) for r in rows])}")
        under = sum(float(r["delay_s"]) <= 3.0 for r in rows)
        retried = sum(int(r["mt_attempts"]) > 1 for r in rows)
        print(f"  within 3 s (SR7 goal): {under}/{len(rows)}" + (f"   ({retried} needed a rate-limit retry)" if retried else ""))

    print("\n=== Whole recordings (all sentences one after another) ===")
    for r in runs:
        print(f"  {r['id']}: {r['sentences']} sentences, audio {r['audio_s']} s, processing {r['wall_s']} s "
              f"(stt {r['asr_total_s']} s + translation {r['mt_total_s']} s), x{r['realtime_factor']} real time")
    print(f"  WHOLE RUN: {run_wall:.1f} s wall time for {len(runs)} recordings / {len(sentences)} sentences")

    scored = [s for s in sentences if s["reference"] and s["asr_model_used"] != "reference"]
    if scored:
        print("\n=== Speech-to-text accuracy (WER / CER; lower is better) ===")
        by_rec = defaultdict(list)
        for s in scored:
            by_rec[(s["source"], s["condition"], s["language"])].append(s)
        for (source, condition, lang), rows in sorted(by_rec.items()):
            ref = [normalize(r["reference"], lang) or "-" for r in rows]
            hyp = [normalize(r["transcript"], lang) for r in rows]
            print(f"  {source}/{condition} {lang}: WER {jiwer.wer(ref, hyp):.3f}   CER {jiwer.cer(ref, hyp):.3f}   ({len(rows)} sentences)")

    print("\n=== Translation quality vs the other-language script (BLEU, chrF; higher is better) ===")
    by_group = defaultdict(list)
    for s in sentences:
        if s["reference_translation"]:
            by_group[(s["source"], s["condition"], s["language"])].append(s)
    for (source, condition, lang), rows in sorted(by_group.items()):
        hyps, refs = [r["translation"] for r in rows], [[r["reference_translation"] for r in rows]]
        print(f"  {source}/{condition} {lang}->{OTHER[lang]}: BLEU {sacrebleu.corpus_bleu(hyps, refs).score:5.1f}   "
              f"chrF {sacrebleu.corpus_chrf(hyps, refs).score:5.1f}   ({len(rows)} sentences)")
    if not by_group:
        print("  (no reference translations for these recordings)")


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--manifest", type=Path)
    p.add_argument("--provider", choices=list(PROVIDERS), default="openrouter")
    p.add_argument("--base-url", help="override the provider's address (e.g. OmniRoute on another port)")
    p.add_argument("--mt-model", help="translation model; default depends on --provider")
    p.add_argument("--fallback-models", nargs="*", help="OpenRouter only: models tried if the first fails")
    p.add_argument("--asr-model", help="audio-capable speech-to-text model on the router; default depends on "
                   "--provider. 'reference' = skip speech-to-text and translate the script text")
    p.add_argument("--language", choices=["given", "auto"], default="given",
                   help="given: speech-to-text is told the language; auto: it is not")
    p.add_argument("--reasoning-effort", default="none",
                   help="Gemini only: thinking level (none, minimal, low, medium, high; '' = model default)")
    p.add_argument("--max-tokens", type=int, default=400)
    p.add_argument("--max-attempts", type=int, default=4)
    p.add_argument("--retry-wait", type=float, default=10.0, help="seconds; grows with each attempt")
    p.add_argument("--no-split", action="store_true", help="send each glasses session as one piece")
    p.add_argument("--limit", type=int, default=0, help="only the first N recordings")
    p.add_argument("--list-models", action="store_true", help="list the router's models (free ones for OpenRouter)")
    a = p.parse_args()

    prov = PROVIDERS[a.provider]
    a.mt_model = a.mt_model or prov["model"]
    a.asr_model = a.asr_model or prov["asr_model"]
    a.fallback_models = prov["fallbacks"] if a.fallback_models is None else a.fallback_models
    key = load_key(prov["key"])
    if not key and prov["key_required"] and not a.list_models:
        raise SystemExit(f"No {prov['key']}. Put a line {prov['key']}=... in research/asr/.env "
                         f"(or set the environment variable).")
    client = OpenAI(base_url=a.base_url or prov["base_url"], api_key=key or "none", timeout=120, max_retries=0)

    if a.list_models:
        ids = sorted(m.id.removeprefix("models/") for m in client.models.list())
        if a.provider == "openrouter":
            ids = [i for i in ids if i.endswith(":free") or i == "openrouter/free"]
        print("\n".join(ids) or "(none)")
        return
    if not a.manifest:
        p.error("--manifest is required")
    if not a.mt_model or not a.asr_model:
        p.error(f"--mt-model and --asr-model are required for {a.provider} (see --list-models)")
    reference_asr = a.asr_model == "reference"

    rows = read_manifest(a.manifest)
    if a.limit:
        rows = rows[: a.limit]
    scripts = {k: [l.strip() for l in v.read_text(encoding="utf-8").splitlines() if l.strip()] for k, v in SCRIPTS.items()}
    safe = lambda m: m.replace("/", "_").replace(":", "-")
    tag = f"{a.manifest.stem}__{a.provider}__{safe(a.asr_model)}__{safe(a.mt_model)}"
    sent_out = ASR_DIR / "results" / "router" / f"{tag}__sentences.csv"
    run_out = ASR_DIR / "results" / "router" / f"{tag}__runs.csv"

    print(f"speech-to-text: {'script text (no speech-to-text)' if reference_asr else f'{a.provider} {a.asr_model} ({a.language})'}   "
          f"translation: {a.provider} {a.mt_model}" + (f" (fallbacks: {', '.join(a.fallback_models)})" if a.fallback_models else "") + "\n", flush=True)

    sentences, runs = [], []
    run_start = time.perf_counter()
    for n, r in enumerate(rows, 1):
        lang, target = r["language"], OTHER[r["language"]]
        audio = read_wav(r["audio_path"])
        ref_sents = split_sentences(r["reference"])
        script_ref = ref_sents and [normalize_line(s) for s in ref_sents] == scripts[lang]
        saved = Path(r["audio_path"]).with_name("sentences.json")
        if r["source"] == "fleurs" or a.no_split:
            pieces = [audio]
        elif saved.exists() and len(json.loads(saved.read_text(encoding="utf-8"))["sentences"]) == len(ref_sents):
            pieces = [audio[int(b["start"] * RATE): int(b["end"] * RATE)]
                      for b in json.loads(saved.read_text(encoding="utf-8"))["sentences"]]
        else:
            print(f"  {r['id']}: no sentences.json (run find_sentences.py); cutting at pauses instead")
            pieces = cut_into_sentences(audio, len(ref_sents))
        if script_ref and len(pieces) == len(ref_sents):
            ref_tr = scripts[target]
        elif script_ref and len(pieces) == 1:
            ref_tr = [" ".join(scripts[target])]
        else:
            ref_tr = [""] * len(pieces)

        print(f"[{n}/{len(rows)}] {r['id']} ({lang}->{target}, {len(audio) / RATE:.1f} s, {len(pieces)} piece(s))", flush=True)
        rec_start, asr_total, mt_total = time.perf_counter(), 0.0, 0.0
        if reference_asr and len(pieces) != len(ref_sents):
            pieces = [audio]
            ref_sents = [r["reference"]]
        for i, piece in enumerate(pieces, 1):
            if reference_asr:
                asr = {"text": ref_sents[i - 1], "s": 0.0, "attempts": 0, "model_used": "reference"}
            else:
                asr = transcribe(client, a, piece, lang)
            text, asr_s = asr["text"], asr["s"]
            mt = translate(client, a, text, lang)
            delay = asr_s + mt["total_s"]
            asr_total += asr_s
            mt_total += mt["total_s"]
            sentences.append({
                "id": r["id"], "sentence": i, "source": r["source"], "condition": r["condition"],
                "language": lang, "target_language": target, "audio_s": f"{len(piece) / RATE:.2f}",
                "asr_s": f"{asr_s:.3f}", "asr_attempts": asr["attempts"], "mt_first_token_s": f"{mt['first_s']:.3f}",
                "mt_s": f"{mt['total_s']:.3f}", "mt_attempts": mt["attempts"], "delay_s": f"{delay:.3f}",
                "reference": ref_sents[i - 1] if len(ref_sents) == len(pieces) else "",
                "transcript": text, "translation": mt["translation"], "reference_translation": ref_tr[i - 1],
                "asr_model": a.asr_model, "asr_model_used": asr["model_used"], "provider": a.provider,
                "mt_model_requested": a.mt_model, "mt_model_used": mt["model_used"],
            })
            print(f"   {i:2d}. delay {delay:4.1f} s (stt {asr_s:.1f} + mt {mt['total_s']:.1f})  "
                  f"{text[:45]!r} -> {mt['translation'][:45]!r}", flush=True)
            write_rows(sent_out, SENTENCE_FIELDS, sentences)  # rewritten each time: a stopped run keeps its results
        wall = time.perf_counter() - rec_start
        dur = len(audio) / RATE
        runs.append({"id": r["id"], "language": lang, "target_language": target, "audio_s": f"{dur:.1f}",
                     "sentences": len(pieces), "asr_total_s": f"{asr_total:.1f}", "mt_total_s": f"{mt_total:.1f}",
                     "wall_s": f"{wall:.1f}", "realtime_factor": f"{wall / dur:.2f}", "provider": a.provider,
                     "mt_model_requested": a.mt_model, "asr_model": a.asr_model})
        write_rows(run_out, RUN_FIELDS, runs)

    summarise(sentences, runs, time.perf_counter() - run_start)
    print(f"\nPer-sentence times and translations: {sent_out.relative_to(ASR_DIR)}")
    print(f"Per-recording totals: {run_out.relative_to(ASR_DIR)}")


if __name__ == "__main__":
    main()
