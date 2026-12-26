package com.gasocr.android.engine

import org.json.JSONObject

/** Conservative OCR post-processing and field validation (port of postprocess.py). */
object Postprocess {
    private val confusion: Map<Char, Char> = buildMap {
        for ((k, v) in listOf(
            "O" to "0", "o" to "0", "Q" to "0", "D" to "0", "C" to "0", "c" to "0",
            "I" to "1", "l" to "1", "|" to "1", "!" to "1", "]" to "1", "[" to "1", "i" to "1",
            "Z" to "2", "z" to "2", "S" to "5", "s" to "5", "B" to "8",
            "G" to "6", "b" to "6", "g" to "9", "q" to "9", "T" to "7", "A" to "4", "j" to "3",
        )) put(k[0], v[0])
        for (i in 0..9) put('0' + i, '0' + i)
    }

    private val serialPrefixRe = Regex(
        "^\\s*(?:serial\\s*(?:no\\.?|number|#)?|ser\\.?\\s*no\\.?|s\\s*/\\s*n|sn|no\\.?|n\\s*[º°o]?\\.?|number|#)\\s*[:.\\-]?\\s*",
        RegexOption.IGNORE_CASE,
    )
    private val ocrLabelArtifactRe = Regex("^\\s*[0OoQDCc]\\s*[.,]\\s*(?=\\d)")

    fun mapConfusions(raw: String): Pair<String, Int> {
        val out = StringBuilder()
        var subs = 0
        for (ch in raw) {
            if (ch.isDigit()) {
                out.append(ch)
            } else {
                val c = confusion[ch]
                if (c != null) {
                    out.append(c)
                    subs++
                }
            }
        }
        return Pair(out.toString(), subs)
    }

    fun cleanSerial(raw: String, minDigits: Int = 8, maxDigits: Int = 16): JSONObject {
        val original = raw.trim()
        var body = original.replaceFirst(serialPrefixRe, "")
        body = body.replaceFirst(ocrLabelArtifactRe, "")
        if (body.none { it.isDigit() } && original.any { it.isDigit() }) body = original
        val (digits, subs) = mapConfusions(body)
        val bodyLen = body.replace(Regex("\\s+"), "").length
        val foreign = body.count { it.isLetterOrDigit() && !it.isDigit() && !confusion.containsKey(it) }
        val o = JSONObject()
        if (bodyLen == 0) {
            o.put("text", "").put("valid", false).put("digits", 0).put("substitutions", 0).put("foreign", 0).put("penalty", 1.0)
            return o
        }
        val digitRatio = digits.length.toDouble() / maxOf(1, digits.length + foreign)
        val valid = digits.length in minDigits..maxDigits && digitRatio >= 0.90 && foreign <= 1 && subs <= 2
        val penalty = maxOf(0.35, 1.0 - 0.10 * subs - 0.08 * foreign)
        o.put("text", digits)
        o.put("valid", valid)
        o.put("digits", digits.length)
        o.put("substitutions", subs)
        o.put("foreign", foreign)
        o.put("digit_ratio", PyMath.round(digitRatio, 3))
        o.put("penalty", PyMath.round(penalty, 3))
        return o
    }

    fun formatReading(digitsIn: String, decimalPlaces: Int = 3): Pair<String, Double?> {
        val digits = digitsIn.filter { it.isDigit() }
        if (digits.isEmpty()) return Pair("", null)
        val dp = maxOf(0, decimalPlaces)
        if (dp == 0) return Pair(digits, digits.toDouble())
        val padded = digits.padStart(dp + 1, '0')
        val intPart = padded.substring(0, padded.length - dp)
        val fracPart = padded.substring(padded.length - dp)
        val vs = "$intPart.$fracPart"
        return Pair(vs, vs.toDouble())
    }

    fun cleanDisplay(raw: String, decimalPlaces: Int = 3, minDigits: Int = 7, maxDigits: Int = 8): JSONObject {
        val text = raw.trim()
        val o = JSONObject()
        if (text.isEmpty()) {
            o.put("digits", "").put("value_str", "").put("value", JSONObject.NULL).put("valid", false)
                .put("substitutions", 0).put("foreign", 0).put("penalty", 1.0).put("digit_ratio", 0.0)
            return o
        }
        val compact = text.replace(Regex("\\s+"), "")
        val (digits, subs) = mapConfusions(compact)
        val foreign = compact.count { it.isLetterOrDigit() && !it.isDigit() && !confusion.containsKey(it) }
        val ratio = digits.length.toDouble() / maxOf(1, digits.length + foreign)
        val valid = digits.length in minDigits..maxDigits && ratio >= 0.90 && subs <= 1 && foreign == 0
        val penalty = maxOf(0.30, 1.0 - 0.15 * subs - 0.12 * foreign)
        val (valueStr, value) = formatReading(digits, decimalPlaces)
        o.put("digits", digits)
        o.put("value_str", valueStr)
        o.put("value", if (value == null) JSONObject.NULL else value)
        o.put("valid", valid)
        o.put("substitutions", subs)
        o.put("foreign", foreign)
        o.put("digit_ratio", PyMath.round(ratio, 3))
        o.put("penalty", PyMath.round(penalty, 3))
        return o
    }
}
