package com.gasocr.android.bridge

import android.content.Context
import com.gasocr.android.engine.Detector
import com.gasocr.android.engine.EngineConfig
import com.gasocr.android.engine.ImageOps
import com.gasocr.android.engine.OrientationClassifier
import com.gasocr.android.engine.OrtSupport
import com.gasocr.android.engine.Pipeline
import com.gasocr.android.engine.RecOcr
import com.gasocr.android.engine.SlotCnn
import org.json.JSONArray
import org.json.JSONObject
import org.opencv.android.OpenCVLoader
import java.io.File
import java.util.concurrent.Executors

/**
 * Android-side native engine host: copies the 4 ONNX models from assets to
 * app storage, builds the ONNX Runtime sessions on a single background worker
 * and exposes synchronous status plus queued analysis requests.
 */
class NativeEngine(private val context: Context) {
    enum class State { starting, ready, failed }

    data class Status(val state: State, val error: String? = null, val loadMs: Long? = null)

    private val worker = Executors.newSingleThreadExecutor { r ->
        Thread(r, "gas-ocr-native").apply { isDaemon = true }
    }
    private val loadLock = Any()

    @Volatile
    private var pipeline: Pipeline? = null

    @Volatile
    private var status: Status = Status(State.starting)

    fun status(): Status = status

    /** Queue engine loading/warm-up on the worker. Safe to call repeatedly. */
    fun start() {
        synchronized(loadLock) {
            if (pipeline == null) status = Status(State.starting)
        }
        worker.execute {
            try {
                ensurePipeline()
            } catch (_: Throwable) {
                // status already records the failure
            }
        }
    }

    /** Queue analysis on the same single worker (keeps ORT sessions thread-confined). */
    fun analyzeAsync(bytes: ByteArray, source: String, onSuccess: (String) -> Unit, onError: (Throwable) -> Unit) {
        worker.execute {
            try {
                val p = ensurePipeline()
                val img = ImageOps.decodeAndApplyExif(bytes)
                try {
                    val result = p.analyze(img, source)
                    onSuccess(result.toString())
                } finally {
                    img.release()
                }
            } catch (t: Throwable) {
                onError(t)
            }
        }
    }

    private fun ensurePipeline(): Pipeline {
        pipeline?.let { return it }
        synchronized(loadLock) {
            pipeline?.let { return it }
            status = Status(State.starting)
            try {
                val t0 = System.nanoTime()
                val p = buildPipeline()
                warmup(p)
                val ms = (System.nanoTime() - t0) / 1_000_000L
                pipeline = p
                status = Status(State.ready, null, ms)
                return p
            } catch (t: Throwable) {
                status = Status(State.failed, describe(t))
                throw t
            }
        }
    }

    private fun describe(t: Throwable): String {
        val msg = t.message?.takeIf { it.isNotBlank() } ?: t.javaClass.name
        val cause = t.cause
        return if (cause != null && cause !== t && !cause.message.isNullOrBlank()) "$msg (${cause.javaClass.simpleName}: ${cause.message})" else msg
    }

    private fun readAsset(path: String): String =
        context.assets.open(path).bufferedReader(Charsets.UTF_8).use { it.readText() }

    private fun copyAsset(path: String, dest: File) {
        dest.parentFile?.mkdirs()
        context.assets.open(path).use { input ->
            dest.outputStream().use { output -> input.copyTo(output) }
        }
    }

    private fun prepareAssets(): File {
        if (!OpenCVLoader.initLocal()) throw IllegalStateException("OpenCV native library failed to load")
        val base = "engine/v1"
        val dir = File(context.filesDir, "engine/v1")
        if (!dir.exists()) dir.mkdirs()
        val manifest = JSONObject(readAsset("$base/manifest.json"))
        val models = manifest.optJSONArray("models") ?: JSONArray()
        for (i in 0 until models.length()) {
            val m = models.getJSONObject(i)
            val file = m.getString("file")
            val expected = m.optLong("bytes", -1L)
            val dest = File(dir, file)
            if (!dest.exists() || dest.length() != expected) {
                copyAsset("$base/$file", dest)
            }
        }
        for (name in listOf("engine_config.json", "rec_chars.json")) {
            copyAsset("$base/$name", File(dir, name))
        }
        return dir
    }

    private fun buildPipeline(): Pipeline {
        val dir = prepareAssets()
        val cfgJson = File(dir, "engine_config.json").readText(Charsets.UTF_8)
        val cfg = EngineConfig(cfgJson)
        val charsArr = JSONArray(File(dir, "rec_chars.json").readText(Charsets.UTF_8))
        val chars = (0 until charsArr.length()).map { charsArr.getString(it) }
        val intra = cfg.i("runtime.onnx_intra_threads", 0)
        val inter = cfg.i("runtime.onnx_inter_threads", 0)
        val ort = OrtSupport()
        val detector = Detector(
            File(dir, "detector_v3_960.onnx").absolutePath, ort,
            imgsz = cfg.i("detector.imgsz", 960),
            confThreshold = cfg.f("detector.conf_threshold", 0.25f),
            iouThreshold = cfg.f("detector.nms_iou", 0.70f),
            intraThreads = intra, interThreads = inter,
        )
        val orientation = OrientationClassifier(
            File(dir, "orientation_4class.onnx").absolutePath, ort,
            imgsz = cfg.i("orientation.imgsz", 256),
            inputName = cfg.s("orientation.input_name", "images") ?: "images",
            temperature = 0.4,
            intraThreads = intra,
        )
        val slotCnn = SlotCnn(File(dir, "slot_digit_cnn.onnx").absolutePath, ort, intraThreads = intra)
        val rec = RecOcr(File(dir, "ppocr_v5_en_rec_mobile.onnx").absolutePath, ort, chars, intraThreads = intra)
        return Pipeline(cfg, cfgJson, detector, orientation, slotCnn, rec)
    }

    /** Force every session to allocate its weights before reporting ready. */
    private fun warmup(p: Pipeline) {
        p.warmup()
    }
}
