package com.gasocr.android.engine

import org.json.JSONArray
import org.json.JSONObject

/** Thin typed reader over engine_config.json (converted from the reference YAML). */
class EngineConfig(json: String) {
    val raw: JSONObject = JSONObject(json)

    private fun node(path: String): Any? {
        var cur: Any? = raw
        for (part in path.split('.')) {
            if (cur !is JSONObject || !cur.has(part) || cur.isNull(part)) return null
            cur = cur.get(part)
        }
        return cur
    }

    fun obj(path: String): JSONObject? = node(path) as? JSONObject

    fun has(path: String): Boolean = node(path) != null

    fun d(path: String, def: Double): Double {
        val v = node(path) ?: return def
        return when (v) {
            is Number -> v.toDouble()
            is String -> v.toDoubleOrNull() ?: def
            else -> def
        }
    }

    fun f(path: String, def: Float): Float = d(path, def.toDouble()).toFloat()

    fun i(path: String, def: Int): Int {
        val v = node(path) ?: return def
        return when (v) {
            is Number -> v.toInt()
            is String -> v.toIntOrNull() ?: def
            else -> def
        }
    }

    fun b(path: String, def: Boolean): Boolean {
        val v = node(path) ?: return def
        return v as? Boolean ?: def
    }

    fun s(path: String, def: String? = null): String? {
        val v = node(path) ?: return def
        return v.toString()
    }

    fun strList(path: String): List<String>? {
        val a = node(path) as? JSONArray ?: return null
        return (0 until a.length()).map { a.get(it).toString() }
    }

    fun dblList(path: String): List<Double>? {
        val a = node(path) as? JSONArray ?: return null
        return (0 until a.length()).map { (a.get(it) as Number).toDouble() }
    }

    /** Map of flag -> list of ops, e.g. preprocess.rescue_ops. */
    fun opsMap(path: String): Map<String, List<String>> {
        val o = obj(path) ?: return emptyMap()
        val out = LinkedHashMap<String, List<String>>()
        for (k in o.keys()) {
            val a = o.optJSONArray(k) ?: continue
            out[k] = (0 until a.length()).map { a.get(it).toString() }
        }
        return out
    }

    /** Map of string -> number, e.g. preview weights. */
    fun doubleMap(path: String): Map<String, Double> {
        val o = obj(path) ?: return emptyMap()
        val out = LinkedHashMap<String, Double>()
        for (k in o.keys()) {
            val v = o.opt(k)
            if (v is Number) out[k] = v.toDouble()
        }
        return out
    }
}
