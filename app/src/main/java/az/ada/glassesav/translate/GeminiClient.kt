package az.ada.glassesav.translate

import android.util.Log
import java.io.IOException
import java.net.HttpURLConnection
import java.net.URL
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.util.Base64
import org.json.JSONArray
import org.json.JSONObject

/** The two languages of the paper. [code] is the BCP-47 code; [title] is used in the prompts. */
enum class Lang(val code: String, val title: String) {
  EN("en", "English"),
  AZ("az", "Azerbaijani");

  val other: Lang
    get() = if (this == EN) AZ else EN
}

/**
 * The three cloud steps of the cascade y = TTS(MT(ASR(s))) (paper Eq. 3), with the models chosen from the
 * benchmark in research/asr (2026-12-02):
 *   speech-to-text  gemini-3.5-flash-lite   (OpenAI-compatible chat endpoint, audio sent as input_audio)
 *   translation     gemini-3.5-flash-lite   (same endpoint, text in -> text out)
 *   text-to-speech  gemini-3.8-flash-tts    (native endpoint, streamed, voice "Kore")
 * Prompts and settings are the same as research/asr/stage_benchmark.py, so the app behaves like the tests.
 *
 * Blocking calls: run them on a background thread. Every call returns how long it took (ms).
 */
class GeminiClient(private val apiKey: String) {
  class Timed<T>(val value: T, val ms: Long)

  class ApiException(val code: Int, message: String) : IOException(message)

  /**
   * Called when a request was refused and is retried once: (step, HTTP code), e.g. ("speech-to-text", 429).
   * 429 = too many requests (free-tier rate limit); 5xx = server busy. The step's time then includes the
   * [RETRY_WAIT_MS] wait, so the screen can mark that sentence as slowed by the limit, not by the model.
   */
  @Volatile var onRetry: ((String, Int) -> Unit)? = null

  /** Speech-to-text. [pcm] is 16-bit mono at [rate] Hz. The language is given, as in the benchmark. */
  fun transcribe(pcm: ShortArray, rate: Int, lang: Lang): Timed<String> {
    val audio = JSONObject().put("data", Base64.getEncoder().encodeToString(wav(pcm, rate))).put("format", "wav")
    val content =
        JSONArray()
            .put(
                JSONObject()
                    .put("type", "text")
                    .put(
                        "text",
                        "The speech is in ${lang.title}. Transcribe this speech exactly as spoken, in its original " +
                            "language and script. Reply with the transcript only: no translation, no notes, no quotes.",
                    )
            )
            .put(JSONObject().put("type", "input_audio").put("input_audio", audio))
    val body =
        JSONObject()
            .put("model", STT_MODEL)
            .put("messages", JSONArray().put(JSONObject().put("role", "user").put("content", content)))
            .put("temperature", 0)
            .put("max_tokens", 400)
            .put("reasoning_effort", "low") // 3.5 models reject "none"; "low" was as fast in tests
    return timed { chat(STEP_STT, body) }
  }

  /** Text translation from [from] into the other language. */
  fun translate(text: String, from: Lang): Timed<String> {
    val to = from.other
    val messages =
        JSONArray()
            .put(
                JSONObject()
                    .put("role", "system")
                    .put(
                        "content",
                        "You translate spoken ${from.title} into ${to.title} for a live conversation. Reply with the " +
                            "${to.title} translation only, nothing else: no notes, no quotes.",
                    )
            )
            .put(JSONObject().put("role", "user").put("content", text))
    val body =
        JSONObject()
            .put("model", MT_MODEL)
            .put("messages", messages)
            .put("temperature", 0)
            .put("max_tokens", 600)
            .put("reasoning_effort", "low")
    return timed { chat(STEP_MT, body) }
  }

  /**
   * Text-to-speech, streamed: [onAudio] gets 16-bit mono PCM pieces (and their sample rate) as soon as they
   * arrive, so playback can start before the whole sentence is generated. Returns the time to the first
   * audio piece (ms) and the total time (ms).
   */
  class Speech(val firstMs: Long, val totalMs: Long, val model: String)

  /** Voice models that answered 429 (free-tier daily limit) in this app run; skipped from then on. */
  private val exhaustedTts = java.util.Collections.synchronizedSet(mutableSetOf<String>())

  /**
   * Text-to-speech with fallback: tries [TTS_MODELS] in order. A model that answers 429 (free tier: only ~10
   * requests per model per day, seen 2026-12-03) is skipped for the rest of the run and the next one is used
   * at once; this is reported through [onRetry] and the model used is returned, so results stay traceable.
   */
  fun speak(text: String, onAudio: (ByteArray, Int) -> Unit): Speech {
    var last: ApiException? = null
    for (model in TTS_MODELS) {
      if (model in exhaustedTts) continue
      try {
        val (first, total) = speakWith(model, text, onAudio)
        return Speech(first, total, model)
      } catch (e: ApiException) {
        if (e.code != 429) throw e
        exhaustedTts += model
        onRetry?.invoke("$STEP_TTS ($model)", e.code)
        last = e
      }
    }
    throw ApiException(
        429,
        "$STEP_TTS: all voice models refused (${describe(429)}): ${TTS_MODELS.joinToString()}. " +
            "Free-tier daily limits are used up; turn on billing or wait for the daily reset. ${last?.message ?: ""}",
    )
  }

  private fun speakWith(model: String, text: String, onAudio: (ByteArray, Int) -> Unit): Pair<Long, Long> {
    val body =
        JSONObject()
            .put("contents", JSONArray().put(JSONObject().put("parts", JSONArray().put(JSONObject().put("text", text)))))
            .put(
                "generationConfig",
                JSONObject()
                    .put("responseModalities", JSONArray().put("AUDIO"))
                    .put(
                        "speechConfig",
                        JSONObject()
                            .put(
                                "voiceConfig",
                                JSONObject().put("prebuiltVoiceConfig", JSONObject().put("voiceName", VOICE)),
                            ),
                    ),
            )
    val t0 = System.nanoTime()
    var firstMs = -1L
    withRetry(STEP_TTS, retry429 = false) {
      val conn = open("$NATIVE_BASE/models/$model:streamGenerateContent?alt=sse", native = true)
      send(conn, body)
      conn.inputStream.bufferedReader(Charsets.UTF_8).useLines { lines ->
        for (line in lines) {
          if (!line.startsWith("data:")) continue
          val parts =
              JSONObject(line.substring(5).trim())
                  .optJSONArray("candidates")
                  ?.optJSONObject(0)
                  ?.optJSONObject("content")
                  ?.optJSONArray("parts") ?: continue
          for (i in 0 until parts.length()) {
            val inline = parts.optJSONObject(i)?.optJSONObject("inlineData") ?: continue
            val (pcm, rate) = pcmFrom(inline.optString("mimeType"), Base64.getDecoder().decode(inline.optString("data")))
            if (pcm.isEmpty()) continue
            if (firstMs < 0) firstMs = (System.nanoTime() - t0) / 1_000_000
            onAudio(pcm, rate)
          }
        }
      }
    }
    if (firstMs < 0) throw IOException("text-to-speech returned no audio")
    return firstMs to (System.nanoTime() - t0) / 1_000_000
  }

  // ---------------------------------------------------------------- HTTP

  private fun chat(step: String, body: JSONObject): String =
      withRetry(step) {
        val conn = open("$NATIVE_BASE/openai/chat/completions", native = false)
        send(conn, body)
        val json = JSONObject(conn.inputStream.bufferedReader(Charsets.UTF_8).readText())
        json.getJSONArray("choices").getJSONObject(0).getJSONObject("message").optString("content").trim()
      }

  private fun open(url: String, native: Boolean): HttpURLConnection =
      (URL(url).openConnection() as HttpURLConnection).apply {
        requestMethod = "POST"
        connectTimeout = 10_000
        readTimeout = 30_000
        doOutput = true
        setRequestProperty("Content-Type", "application/json")
        if (native) setRequestProperty("x-goog-api-key", apiKey)
        else setRequestProperty("Authorization", "Bearer $apiKey")
      }

  private fun send(conn: HttpURLConnection, body: JSONObject) {
    conn.outputStream.use { it.write(body.toString().toByteArray(Charsets.UTF_8)) }
    val code = conn.responseCode
    if (code !in 200..299) {
      val err = conn.errorStream?.bufferedReader()?.readText()?.take(300).orEmpty()
      conn.disconnect()
      throw ApiException(code, "HTTP $code: $err")
    }
  }

  /**
   * One quick retry on "too many requests" (429) or "server busy" (5xx), reported through [onRetry]. In a live
   * conversation a long wait is worse than a skipped sentence, so there is only one retry, after 1 s.
   */
  private fun <T> withRetry(step: String, retry429: Boolean = true, block: () -> T): T {
    try {
      return block()
    } catch (e: ApiException) {
      if (e.code < 500 && !(e.code == 429 && retry429)) throw e
      Log.w(TAG, "$step: ${describe(e.code)}; retrying once in ${RETRY_WAIT_MS} ms")
      onRetry?.invoke(step, e.code)
      Thread.sleep(RETRY_WAIT_MS)
      try {
        return block()
      } catch (e2: ApiException) {
        throw ApiException(e2.code, "$step: ${describe(e2.code)}, also after 1 retry. ${e2.message}")
      }
    }
  }

  private inline fun <T> timed(block: () -> T): Timed<T> {
    val t0 = System.nanoTime()
    val v = block()
    return Timed(v, (System.nanoTime() - t0) / 1_000_000)
  }

  companion object {
    private const val TAG = "GeminiClient"
    const val STT_MODEL = "gemini-3.5-flash-lite"
    const val MT_MODEL = "gemini-3.5-flash-lite"
    /** First = the chosen model (benchmark winner); the others are used only when it hits its limit. */
    val TTS_MODELS = listOf("gemini-3.8-flash-tts", "gemini-3.8-flash-lite-tts", "gemini-3.1-flash-tts-preview")
    const val VOICE = "Kore"
    private const val NATIVE_BASE = "https://generativelanguage.googleapis.com/v1beta"
    const val RETRY_WAIT_MS = 1000L
    const val STEP_STT = "speech-to-text"
    const val STEP_MT = "translation"
    const val STEP_TTS = "text-to-speech"

    fun describe(code: Int): String =
        when {
          code == 429 -> "HTTP 429 too many requests (free-tier rate limit)"
          code >= 500 -> "HTTP $code server busy"
          else -> "HTTP $code"
        }

    /** 16-bit mono PCM -> WAV file bytes (what the speech-to-text request expects). */
    fun wav(pcm: ShortArray, rate: Int): ByteArray {
      val data = pcm.size * 2
      val b = ByteBuffer.allocate(44 + data).order(ByteOrder.LITTLE_ENDIAN)
      b.put("RIFF".toByteArray()).putInt(36 + data).put("WAVE".toByteArray())
      b.put("fmt ".toByteArray()).putInt(16).putShort(1).putShort(1).putInt(rate)
      b.putInt(rate * 2).putShort(2).putShort(16)
      b.put("data".toByteArray()).putInt(data)
      for (s in pcm) b.putShort(s)
      return b.array()
    }

    /** Gemini TTS returns raw 16-bit PCM (audio/L16;rate=24000) or a WAV file, depending on the model. */
    fun pcmFrom(mime: String, data: ByteArray): Pair<ByteArray, Int> {
      if (mime.contains("wav", ignoreCase = true)) {
        val b = ByteBuffer.wrap(data).order(ByteOrder.LITTLE_ENDIAN)
        var rate = 24_000
        var pos = 12
        while (pos + 8 <= data.size) {
          val id = String(data, pos, 4, Charsets.US_ASCII)
          val len = b.getInt(pos + 4)
          if (id == "fmt ") rate = b.getInt(pos + 12)
          if (id == "data") return data.copyOfRange(pos + 8, minOf(data.size, pos + 8 + len)) to rate
          pos += 8 + len
        }
        return ByteArray(0) to rate
      }
      val rate = Regex("rate=(\\d+)").find(mime)?.groupValues?.get(1)?.toIntOrNull() ?: 24_000
      return data to rate
    }
  }
}
