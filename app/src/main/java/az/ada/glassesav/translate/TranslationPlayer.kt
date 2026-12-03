package az.ada.glassesav.translate

import android.content.Context
import android.media.AudioAttributes
import android.media.AudioDeviceInfo
import android.media.AudioFormat
import android.media.AudioManager
import android.media.AudioTrack
import android.os.SystemClock
import az.ada.glassesav.audio.AudioRouteDiagnostics
import az.ada.glassesav.audio.ReplayBuffer

/**
 * Plays one translated sentence as it streams in from text-to-speech, on the GLASSES' speakers (their Bluetooth
 * media output), like ReplayBuffer. Use from one background thread: [begin], then [write] for every piece, then
 * [finish].
 *
 * If the glasses' output is missing, or Android routes the sound elsewhere, the sentence is not played unless
 * [allowPhoneSpeaker] was given (a test option: then it plays wherever Android sends it, e.g. the phone speaker).
 */
class TranslationPlayer(context: Context) {
  private val audioManager = context.applicationContext.getSystemService(AudioManager::class.java)
  private var target: AudioDeviceInfo? = null
  private var allowPhone = false
  private var track: AudioTrack? = null
  private var framesWritten = 0L
  private var routeChecked = false

  /** Where the last sentence was played (for the screen). */
  @Volatile var lastRoute: String = ""
    private set

  /** Returns null when ready, or an error message (then nothing will be played). */
  fun begin(glassesName: String?, allowPhoneSpeaker: Boolean): String? {
    release()
    allowPhone = allowPhoneSpeaker
    target = ReplayBuffer.findGlassesOutput(audioManager, glassesName)
    if (target == null && !allowPhoneSpeaker) {
      return "Glasses speakers not found: check that 'Media audio' is on for the glasses in Android Bluetooth " +
          "settings (or turn on 'Play on phone if glasses fail')."
    }
    return null
  }

  /** Plays one piece of 16-bit mono PCM. Returns an error message if playback had to stop, else null. */
  fun write(pcm: ByteArray, rate: Int): String? {
    val t = track ?: open(rate) ?: return "Could not open audio output."
    var off = 0
    while (off < pcm.size) {
      val n = t.write(pcm, off, pcm.size - off)
      if (n < 0) return "Audio output error $n"
      off += n
    }
    framesWritten += pcm.size / 2
    if (!routeChecked) {
      val routed = t.routedDevice
      if (routed != null) {
        routeChecked = true
        lastRoute = AudioRouteDiagnostics.describe(routed)
        if (routed.type !in ReplayBuffer.GLASSES_OUTPUT_TYPES && !allowPhone) {
          release()
          return "Translation was routed to $lastRoute, not the glasses. Not played."
        }
      }
    }
    return null
  }

  /** Waits until everything written has been played (max ~20 s), then frees the output. */
  fun finish() {
    val t = track ?: return
    val deadline = SystemClock.elapsedRealtime() + 20_000
    while (SystemClock.elapsedRealtime() < deadline) {
      val played = t.playbackHeadPosition.toLong() and 0xFFFFFFFFL
      if (played >= framesWritten) break
      Thread.sleep(20)
    }
    release()
  }

  fun release() {
    track?.let {
      runCatching { it.stop() }
      it.release()
    }
    track = null
    framesWritten = 0
    routeChecked = false
  }

  private fun open(rate: Int): AudioTrack? {
    val minBuf = AudioTrack.getMinBufferSize(rate, AudioFormat.CHANNEL_OUT_MONO, AudioFormat.ENCODING_PCM_16BIT)
    val t =
        runCatching {
              AudioTrack.Builder()
                  .setAudioAttributes(
                      AudioAttributes.Builder()
                          .setUsage(AudioAttributes.USAGE_MEDIA)
                          .setContentType(AudioAttributes.CONTENT_TYPE_SPEECH)
                          .build()
                  )
                  .setAudioFormat(
                      AudioFormat.Builder()
                          .setSampleRate(rate)
                          .setChannelMask(AudioFormat.CHANNEL_OUT_MONO)
                          .setEncoding(AudioFormat.ENCODING_PCM_16BIT)
                          .build()
                  )
                  .setBufferSizeInBytes(maxOf(minBuf * 4, rate)) // ~0.5 s
                  .setTransferMode(AudioTrack.MODE_STREAM)
                  .build()
            }
            .getOrNull() ?: return null
    target?.let { t.setPreferredDevice(it) }
    t.play()
    track = t
    return t
  }
}
