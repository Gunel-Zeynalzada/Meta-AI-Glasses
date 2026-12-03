package az.ada.glassesav.translate

import android.content.Context
import android.os.SystemClock
import android.util.Log
import az.ada.glassesav.pipeline.AudioChunk
import az.ada.glassesav.pipeline.AudioChunkProcessor
import java.util.concurrent.Executors
import java.util.concurrent.atomic.AtomicInteger

/**
 * Live translation on the glasses: listens to the glasses microphone, and after each sentence runs
 * speech-to-text -> translation -> text-to-speech (GeminiClient) and plays the translation on the glasses.
 *
 * Register it on the MediaHub as an AudioChunkProcessor while capturing. Sentences are translated one at a time,
 * in order; at most [MAX_WAITING] wait behind the one being translated (more are skipped, so the translation does
 * not fall further and further behind the conversation).
 *
 * While a translation is playing (and [ECHO_GUARD_MS] after), the microphone is ignored: the glasses' microphones
 * would otherwise hear their own speakers and translate the translation.
 *
 * Every sentence is reported through [onTurn] (first with the transcript, then again when finished), with the
 * time of each step, so delays can be reported per stage (paper Table 1, row 5; SR7).
 */
class LiveTranslator(
    context: Context,
    apiKey: String,
    private val glassesName: () -> String?,
    private val onTurn: (Turn) -> Unit,
    private val onStatus: (String) -> Unit,
    private val onLog: (String) -> Unit,
) : AudioChunkProcessor {

  /** One translated sentence. Times in ms; -1 = not reached. */
  data class Turn(
      val id: Int,
      val from: Lang,
      val heard: String = "",
      val translated: String = "",
      val speechSeconds: Double = 0.0,
      /** speaker stopped -> sentence end detected (the pause the detector waits for) */
      val pauseMs: Long = -1,
      val sttMs: Long = -1,
      val mtMs: Long = -1,
      /** translated text sent -> first sound from text-to-speech */
      val ttsFirstMs: Long = -1,
      /** Voice model that spoke this sentence (a fallback is used when the first hits its daily limit). */
      val voiceModel: String = "",
      /** speaker stopped -> first translated sound played: what the wearer waits (SR7 target <= 3000 ms) */
      val totalMs: Long = -1,
      val playedOn: String = "",
      val done: Boolean = false,
      val error: String? = null,
      /**
       * Steps that were refused and retried, e.g. "speech-to-text: HTTP 429 too many requests (free-tier rate
       * limit)". Each retry adds GeminiClient.RETRY_WAIT_MS to that step's time, so such a sentence's delay is
       * partly caused by the API limit, not the model: report it separately (like "attempts" in stage_benchmark).
       */
      val retries: List<String> = emptyList(),
  )

  private val client = GeminiClient(apiKey)
  private val player = TranslationPlayer(context)
  private val worker = Executors.newSingleThreadExecutor { r -> Thread(r, "live-translator") }
  private val waiting = AtomicInteger(0)
  private val nextId = AtomicInteger(1)
  /** Increased by [stop]; work queued before that is skipped. */
  private val generation = AtomicInteger(0)

  @Volatile var from: Lang = Lang.EN
  @Volatile var allowPhoneSpeaker: Boolean = false
  @Volatile private var playing = false
  @Volatile private var muteUntilNs = 0L
  @Volatile private var resetDetector = false

  // Only touched on the MediaHub audio thread.
  private val detector = UtteranceDetector(::onUtterance)

  // Retries of the sentence being translated; only touched on the worker thread (the client calls onRetry there).
  private val retries = mutableListOf<String>()

  init {
    client.onRetry = { step, code ->
      retries += "$step: ${GeminiClient.describe(code)}"
      onLog("Translation: $step refused (${GeminiClient.describe(code)}); retrying once in ${GeminiClient.RETRY_WAIT_MS} ms")
    }
  }

  override fun onAudioChunk(chunk: AudioChunk) {
    if (chunk.channels != 1) return
    if (resetDetector || playing || SystemClock.elapsedRealtimeNanos() < muteUntilNs) {
      resetDetector = false
      detector.reset()
      return
    }
    detector.feed(chunk.pcm, chunk.sampleRate, chunk.arrivalElapsedNs)
  }

  /** Cancels waiting sentences and the current playback (e.g. at Stop or when the direction changes). */
  fun stop() {
    generation.incrementAndGet()
    resetDetector = true
  }

  fun shutdown() {
    stop()
    worker.shutdownNow()
  }

  private fun onUtterance(u: UtteranceDetector.Utterance) {
    if (waiting.get() >= MAX_WAITING) {
      onLog("Translation: skipped a ${"%.1f".format(u.seconds)} s sentence (still translating earlier ones)")
      return
    }
    waiting.incrementAndGet()
    val gen = generation.get()
    val lang = from
    worker.execute {
      waiting.decrementAndGet()
      if (gen == generation.get()) process(u, lang, gen)
    }
  }

  private fun process(u: UtteranceDetector.Utterance, lang: Lang, gen: Int) {
    var turn =
        Turn(
            id = nextId.getAndIncrement(),
            from = lang,
            speechSeconds = u.seconds,
            pauseMs = (u.detectedNs - u.speechEndNs) / 1_000_000,
        )
    retries.clear()
    try {
      onStatus("Transcribing ${lang.title} (${"%.1f".format(u.seconds)} s)...")
      val stt = client.transcribe(u.pcm, u.rate, lang)
      if (stt.value.length < 2) {
        onLog("Translation: no speech recognised in a ${"%.1f".format(u.seconds)} s sound; ignored")
        return
      }
      turn = turn.copy(heard = stt.value, sttMs = stt.ms)
      report(turn)
      if (gen != generation.get()) return

      onStatus("Translating into ${lang.other.title}...")
      val mt = client.translate(stt.value, lang)
      turn = turn.copy(translated = mt.value, mtMs = mt.ms)
      report(turn)
      if (gen != generation.get() || mt.value.isBlank()) return

      onStatus("Speaking ${lang.other.title}...")
      player.begin(glassesName(), allowPhoneSpeaker)?.let { err ->
        turn = turn.copy(error = err, done = true)
        report(turn)
        return
      }
      var firstSoundNs = 0L
      var playError: String? = null
      playing = true
      val speech =
          client.speak(mt.value) { pcm, rate ->
            if (gen != generation.get()) throw Cancelled()
            if (playError != null) return@speak
            if (firstSoundNs == 0L) firstSoundNs = SystemClock.elapsedRealtimeNanos()
            playError = player.write(pcm, rate)
          }
      player.finish()
      turn =
          turn.copy(
              ttsFirstMs = speech.firstMs,
              voiceModel = speech.model,
              totalMs = if (firstSoundNs > 0) (firstSoundNs - u.speechEndNs) / 1_000_000 else -1,
              playedOn = player.lastRoute,
              error = playError,
              done = true,
          )
      report(turn)
      onLog(
          "Translation #${turn.id} ${lang.code}->${lang.other.code}: speech ${"%.1f".format(u.seconds)} s; " +
              "pause ${turn.pauseMs} + stt ${turn.sttMs} + mt ${turn.mtMs} + tts first sound ${turn.ttsFirstMs} ms (${turn.voiceModel}) " +
              "=> first sound ${turn.totalMs} ms after the speaker stopped; played on ${turn.playedOn}" +
              (if (retries.isEmpty()) "" else "; RETRIED (adds ${GeminiClient.RETRY_WAIT_MS} ms each): ${retries.joinToString()}")
      )
    } catch (_: Cancelled) {
      onLog("Translation #${turn.id} cancelled")
    } catch (e: Exception) {
      Log.e(TAG, "Translation failed", e)
      turn = turn.copy(error = e.message ?: e.javaClass.simpleName, done = true)
      report(turn)
    } finally {
      player.release()
      if (playing) {
        playing = false
        muteUntilNs = SystemClock.elapsedRealtimeNanos() + ECHO_GUARD_MS * 1_000_000L
      }
      onStatus("Listening (${from.title} -> ${from.other.title})")
    }
  }

  /** Reports the sentence with the retries made so far (free-tier limit / busy server). */
  private fun report(t: Turn) = onTurn(t.copy(retries = retries.toList()))

  private class Cancelled : RuntimeException()

  private companion object {
    const val TAG = "LiveTranslator"
    const val MAX_WAITING = 2
    const val ECHO_GUARD_MS = 400L
  }
}
