# Speech recognition (ASR) evaluation

Offline step 1 of the translation pipeline in the paper, `y = TTS(MT(ASR(s)))`: turn the audio
captured by the glasses into text, and measure how well each candidate model does it, before
**freezing one model** for RQ2 (which keeps ASR fixed while extraction quality varies).

Everything here runs on the laptop in Python. Nothing in this folder is part of the Android app.

## Setup (Windows, once per computer)

Needs Python 3.10+ (tested with 3.12). In a terminal in this folder (`research\asr`):

```powershell
python -m venv .venv
```
```powershell
.\.venv\Scripts\Activate.ps1
```
```powershell
pip install -r requirements.txt
```

If `Activate.ps1` is blocked, run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once.
Every later session: just run the `Activate.ps1` line again.

**Known problem: Python crashes with "Segmentation fault" / "access violation".** That comes from
`onnxruntime` (used only for the Silero voice-activity filter) when Windows' Microsoft C++ runtime
is older than 14.40. Check with
`(Get-Item C:\Windows\System32\msvcp140.dll).VersionInfo.ProductVersion` in PowerShell. Fix: install
or **Repair** the latest *Microsoft Visual C++ Redistributable x64*
(https://aka.ms/vs/17/release/vc_redist.x64.exe). The Whisper engine (`ctranslate2`) crashes the
same way when loading a model. Temporary workaround that only touches `.venv`: copy a new
`msvcp140*.dll` (14.40+) that another package ships, e.g. from
`.venv\Lib\site-packages\pyarrow.libs\` or `numpy.libs\`, as `msvcp140.dll` into both
`.venv\Lib\site-packages\ctranslate2\` and `.venv\Lib\site-packages\onnxruntime\capi\`.

Models are downloaded automatically on first use (large-v3 ≈ 3 GB, large-v3-turbo ≈ 1.6 GB, small
≈ 0.5 GB) into the Hugging Face cache in your user folder.

## Workflow

### 1. Test audio

**FLEURS** (benchmark cited in the paper). Downloads each test archive once (Azerbaijani ≈ 590 MB,
English ≈ 290 MB), then extracts the chosen sentences into `data/fleurs/`:
```powershell
python make_fleurs_manifest.py --n 50 --manifest manifests/fleurs.csv
```

**Your own glasses recordings** (most important: real glasses microphones). For each recording:
1. In the app, tap **Start**, read every line of `scripts/en_script.txt` (or `az_script.txt`) in
   order with a short pause between sentences, tap **Stop**, then **Save**.
2. Copy the sessions to the laptop (from this folder):
   ```powershell
   adb pull /sdcard/Android/data/az.ada.glassesav/files/sessions data/sessions
   ```
3. Add each session to a manifest, labelling who spoke and the conditions:
   ```powershell
   python make_session_manifest.py --session data/sessions/<session-folder> --script scripts/en_script.txt --language en --condition wearer_quiet --manifest manifests/glasses.csv --append
   ```

Suggested conditions (one session each, per language): `wearer_quiet` (wearer reads),
`partner_1m` (a partner 1 m in front reads, wearer silent), `partner_noise` (same with background
noise, e.g. a café or recorded babble), `overlap` (partner reads while someone else talks).
These match the paper's question of how well the glasses capture the *conversation partner*.

Record **one script per capture**. If two scripts ended up in one capture, split it first:
```powershell
python split_session.py --session data/sessions/<session-folder>
```
lists the pauses and suggests the longest one; then `--at <seconds>` writes
`<session>_part1` and `<session>_part2`, which you add like normal sessions.

The scripts' wording matters for scoring: if a reader changes a word, it counts as an error. Have
a native speaker check `az_script.txt` and edit it freely; the evaluation uses whatever the file
says.

### 2. Transcribe
```powershell
python transcribe.py --manifest manifests/fleurs.csv --model large-v3
```
```powershell
python transcribe.py --manifest manifests/glasses.csv --model large-v3
```
- `--model`: `large-v3` (paper's reference family), `large-v3-turbo` (faster), `small`/`base`
  (sizes that could run on a phone).
- `--language auto` (default): Whisper detects English vs Azerbaijani itself, as the real system
  must. `--language given` forces the correct language, to measure recognition alone.
- `--limit 3`: quick test on the first 3 files.
- Runs on the CPU by default (`--device cpu --compute-type int8`). This laptop's 2 GB GPU is too
  small for large-v3.

Results go to `results/<manifest>__<model>__<mode>.csv`.

### 3. Score
```powershell
python evaluate.py results/*.csv
```
Prints and saves (`results/summary.csv`) per model, language mode, source, condition and language:
- **WER** (word error rate) and **CER** (character error rate). Report CER for Azerbaijani too:
  one wrong suffix makes a whole long word wrong in WER.
- **LID**: how often the detected language was correct (meaningful with `--language auto`).
- **med s** and **RTF**: median processing time per file and real-time factor (processing time ÷
  audio length; below 1 = faster than real time). Relevant to the paper's 3 s target (SR7).

`--details` prints every normalised reference and hypothesis, to see *what* went wrong.

Text is normalised identically on both sides before scoring (`common.py`): lowercase with
Azerbaijani `I→ı`, `İ→i`, punctuation removed. Numbers are not converted, so "10" vs "ten" is an
error; the provided scripts avoid numbers.

### 4. OpenAI pipeline: delay and translation quality

Runs the paper's cascade `TTS(MT(ASR(s)))` as **three separate OpenAI calls** (speech-to-text →
translation → text-to-speech), sentence by sentence, and times each step. The text in between is
kept, so speech-to-text is scored like Whisper (WER/CER) and translation with BLEU/chrF.

1. **API key, once:** create `research\asr\.env` (Notepad is fine) with one line,
   `OPENAI_API_KEY=sk-...`. It is in `.gitignore`; never commit or share it. Note that OneDrive
   syncs it like any other file.
2. **Find the sentences, once per recording.** Each session is one recording of a whole script, and
   readers barely pause between sentences, so local Whisper turbo's word timings are lined up with the
   script to cut it. This writes `sentences.json` next to each `audio.wav`. Check the printed table:
   ```powershell
   python find_sentences.py --manifest manifests/glasses.csv
   ```
3. **Check which models the key can use** (pick dated versions, so the models stay fixed for RQ2):
   ```powershell
   python openai_pipeline.py --list-models
   ```
4. **Run:**
   ```powershell
   python openai_pipeline.py --manifest manifests/glasses.csv
   ```
   Defaults: `--asr-model gpt-transcribe`, `--mt-model gpt-6-luna`,
   `--tts-model gpt-4o-mini-tts-2025-12-15`, `--voice alloy`, `--language given` (speech-to-text is
   told the language, like a language choice in the app). Try e.g. `--asr-model gpt-4o-transcribe`
   to compare. Checked 2026-11-30: OpenAI's speech endpoint text-to-speech models (`gpt-4o-mini-tts`,
   `tts-1`) are deprecated with shutdown announced for 6 Jan 2027; the replacement
   (`gpt-realtime-2.1-mini`) needs the Realtime API, which this script does not use yet.

It prints, per direction (en→az, az→en), the median / 90th-percentile / maximum time of each step and
the **total delay** = speech-to-text + translation + time until the first translated audio arrives,
and how many sentences stay within the 3 s goal (SR7). Then BLEU and chrF against the other-language
script (the two scripts are line-by-line translations of each other).

The delay includes the internet round trips from the laptop. It does not include the audio getting
from the glasses to the phone, or detecting that the speaker finished the sentence. A phone on mobile
data may be slower.

Outputs: `results/glasses__openai-<model>__given.csv` (speech-to-text; `python evaluate.py
results/*.csv` puts it next to Whisper), `results/openai/..._sentences.csv` (per sentence: texts and
times) and `results/openai/..._audio/` (the translated speech, to listen to, especially the
Azerbaijani voice).

## Files

| File | Purpose |
|---|---|
| `common.py` | text normalisation, manifest reading/writing |
| `make_fleurs_manifest.py` | download FLEURS sample → `data/fleurs/` + manifest |
| `make_session_manifest.py` | add a saved app session (glasses recording) to a manifest |
| `split_session.py` | split one session into two at a pause (two scripts read in one capture) |
| `transcribe.py` | run a Whisper model on a manifest → results CSV |
| `find_sentences.py` | find each script sentence's start/end in a recording → `sentences.json` |
| `openai_pipeline.py` | OpenAI speech-to-text → translation → text-to-speech per sentence, with timings |
| `evaluate.py` | WER / CER / language-ID accuracy / speed per group |
| `scripts/*.txt` | sentences to read aloud when recording test sessions |

Not in git (see the repository `.gitignore`): `.venv/`, `data/`, `manifests/`, `results/`, `.env`. The
recordings and their transcripts contain people's voices and speech; keep them within the team.

## Next steps
1. Run FLEURS (50 sentences/language) with `large-v3` and `large-v3-turbo`, in both language modes.
2. Record the glasses sessions above and score them with the same models.
3. Add SeamlessM4T v2 (speech-to-text) as the third candidate.
4. Freeze one model for RQ2 and record the choice and its scores in the paper.
5. Then the live path: phone → laptop server → transcript on the phone (SR8).
