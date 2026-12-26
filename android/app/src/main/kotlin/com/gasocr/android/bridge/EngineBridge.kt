package com.gasocr.android.bridge

import android.app.Activity
import android.os.Handler
import android.os.Looper
import io.flutter.plugin.common.BinaryMessenger
import io.flutter.plugin.common.MethodChannel

/** Flutter <-> Kotlin MethodChannel bridge (`gas_ocr/engine`). */
object EngineBridge {
    const val CHANNEL = "gas_ocr/engine"

    private val mainHandler = Handler(Looper.getMainLooper())

    @Volatile
    private var engine: NativeEngine? = null

    @JvmStatic
    fun register(activity: Activity, messenger: BinaryMessenger) {
        val eng = NativeEngine(activity.applicationContext)
        engine = eng
        val channel = MethodChannel(messenger, CHANNEL)
        channel.setMethodCallHandler { call, result ->
            when (call.method) {
                "start" -> {
                    eng.start()
                    result.success(null)
                }
                "status" -> result.success(statusMap(eng.status()))
                "analyze" -> {
                    val bytes = call.argument<ByteArray>("bytes")
                    val source = call.argument<String>("source") ?: "image"
                    if (bytes == null || bytes.isEmpty()) {
                        result.error("BAD_ARGS", "image bytes are missing", null)
                    } else {
                        eng.analyzeAsync(
                            bytes,
                            source,
                            onSuccess = { json -> mainHandler.post { result.success(json) } },
                            onError = { error ->
                                mainHandler.post {
                                    result.error(
                                        "ANALYZE_FAILED",
                                        error.message ?: error.javaClass.name,
                                        error.stackTraceToString().take(4000),
                                    )
                                }
                            },
                        )
                    }
                }
                else -> result.notImplemented()
            }
        }
    }

    private fun statusMap(s: NativeEngine.Status): Map<String, Any?> = mapOf(
        "state" to s.state.name,
        "error" to s.error,
        "load_ms" to s.loadMs,
    )
}
