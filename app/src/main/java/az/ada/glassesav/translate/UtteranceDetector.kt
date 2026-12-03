package az.ada.glassesav.translate

import kotlin.math.log10
import kotlin.math.max
import kotlin.math.sqrt

/**
 * Finds sentences (utterances) in the live 16-bit mono audio stream, so each one can be translated as soon as the
 * speaker pauses (UR3/SR7: translation starts after the speaker finishes a sentence).
 *
 * Loudness-based, like research/asr/split_session.py: a 30 ms frame counts as speech when it is louder than the
 * recent noise floor (10th percentile of the last ~10 s of frames) + [ABOVE_NOISE_DB], and louder than -55 dBFS.
 * Tuned on the partner recordings of 2026-12-01 (research/asr/data/sessions): there, glasses speech was only
 * ~5-12 dB above the background (noise ~-41 dBFS, median ~-35 dBFS), so +10 dB missed quiet words; +6 dB with a
 * 0.6 s pause caught most of the speech. Those readers barely paused, so a piece could hold two sentences.
 *   - an utterance starts after [START_MS] of speech (300 ms before it is kept, so the first word is not cut);
 *   - it ends after [END_SILENCE_MS] of silence; utterances with less than [MIN_SPEECH_MS] of speech are ignored
 *     (coughs, clicks); one longer than [MAX_MS] is cut there.
 *
 * Not thread-safe: feed it from one thread (the MediaHub audio thread does that).
 */
class UtteranceDetector(private val onUtterance: (Utterance) -> Unit) {
  /** One detected sentence. Times are SystemClock.elapsedRealtimeNanos(), the clock of AudioChunk.arrivalElapsedNs. */
  class Utterance(val pcm: ShortArray, val rate: Int, val speechEndNs: Long, val detectedNs: Long) {
    val seconds: Double
      get() = pcm.size.toDouble() / rate
  }

  private var rate = 16_000
  private var frameLen = rate * FRAME_MS / 1000
  private val pending = ShortArray(rate) // samples not yet forming a whole frame
  private var pendingLen = 0

  private val history = ArrayDeque<Double>() // frame loudness, for the noise floor
  private var noiseDb = -60.0
  private var framesSinceNoise = 0

  private val preroll = ArrayDeque<ShortArray>()
  private val current = ArrayList<ShortArray>()
  private var inSpeech = false
  private var voicedRun = 0
  private var silenceRun = 0
  private var voicedFrames = 0
  private var lastVoicedNs = 0L

  /** Drops the half-finished utterance (e.g. while the glasses are playing a translation). */
  fun reset() {
    current.clear()
    preroll.clear()
    inSpeech = false
    voicedRun = 0
    silenceRun = 0
    voicedFrames = 0
    pendingLen = 0
  }

  /** Feeds one chunk. [arrivalNs] is when the chunk's LAST sample arrived. */
  fun feed(pcm: ShortArray, sampleRate: Int, arrivalNs: Long) {
    if (sampleRate != rate) {
      rate = sampleRate
      frameLen = rate * FRAME_MS / 1000
      reset()
    }
    var i = 0
    while (i < pcm.size) {
      val n = minOf(frameLen - pendingLen, pcm.size - i)
      pcm.copyInto(pending, pendingLen, i, i + n)
      pendingLen += n
      i += n
      if (pendingLen == frameLen) {
        // time of this frame's last sample: the chunk arrived at arrivalNs with (pcm.size - i) samples after it
        val frameEndNs = arrivalNs - (pcm.size - i) * 1_000_000_000L / rate
        onFrame(pending.copyOf(frameLen), frameEndNs)
        pendingLen = 0
      }
    }
  }

  private fun onFrame(frame: ShortArray, endNs: Long) {
    val db = loudnessDb(frame)
    updateNoise(db)
    val voiced = db > max(noiseDb + ABOVE_NOISE_DB, MIN_SPEECH_DB)

    if (!inSpeech) {
      preroll.addLast(frame)
      while (preroll.size > PREROLL_MS / FRAME_MS) preroll.removeFirst()
      voicedRun = if (voiced) voicedRun + 1 else 0
      if (voicedRun * FRAME_MS >= START_MS) {
        inSpeech = true
        current.addAll(preroll)
        preroll.clear()
        voicedFrames = voicedRun
        silenceRun = 0
        lastVoicedNs = endNs
      }
      return
    }

    current.add(frame)
    if (voiced) {
      voicedFrames++
      silenceRun = 0
      lastVoicedNs = endNs
    } else {
      silenceRun++
    }
    val ended = silenceRun * FRAME_MS >= END_SILENCE_MS
    val tooLong = current.size * FRAME_MS >= MAX_MS
    if (ended || tooLong) {
      // keep a short tail of silence, not the whole pause
      val keepTail = if (ended) KEEP_TAIL_MS / FRAME_MS else 0
      val frames = current.size - silenceRun + minOf(silenceRun, keepTail)
      if (voicedFrames * FRAME_MS >= MIN_SPEECH_MS) {
        val out = ShortArray(frames * frameLen)
        for (f in 0 until frames) current[f].copyInto(out, f * frameLen)
        onUtterance(Utterance(out, rate, lastVoicedNs, endNs))
      }
      current.clear()
      inSpeech = false
      voicedRun = 0
      silenceRun = 0
      voicedFrames = 0
    }
  }

  private fun updateNoise(db: Double) {
    history.addLast(db)
    while (history.size > NOISE_WINDOW_MS / FRAME_MS) history.removeFirst()
    if (++framesSinceNoise >= 10 && history.size >= 10) {
      framesSinceNoise = 0
      val sorted = history.sorted()
      noiseDb = sorted[sorted.size / 10]
    }
  }

  companion object {
    const val FRAME_MS = 30
    const val START_MS = 120
    const val PREROLL_MS = 300
    const val END_SILENCE_MS = 600
    const val KEEP_TAIL_MS = 150
    const val MIN_SPEECH_MS = 400
    const val MAX_MS = 15_000
    const val NOISE_WINDOW_MS = 10_000
    const val ABOVE_NOISE_DB = 6.0
    const val MIN_SPEECH_DB = -55.0

    fun loudnessDb(frame: ShortArray): Double {
      var sum = 0.0
      for (s in frame) {
        val x = s / 32768.0
        sum += x * x
      }
      return 20 * log10(sqrt(sum / frame.size.coerceAtLeast(1)) + 1e-9)
    }
  }
}
