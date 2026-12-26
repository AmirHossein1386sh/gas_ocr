package com.gasocr.android.engine

import java.math.BigDecimal
import java.math.RoundingMode

/** Python-compatible rounding helpers (half-to-even). */
object PyMath {
    fun round(x: Double, nd: Int = 0): Double {
        if (x.isNaN() || x.isInfinite()) return x
        return BigDecimal.valueOf(x).setScale(nd, RoundingMode.HALF_EVEN).toDouble()
    }

    fun roundF(x: Float, nd: Int = 0): Double = round(x.toDouble(), nd)

    /** Python int(round(x)): round-half-to-even to integral double then truncate. */
    fun roundInt(x: Double): Int = Math.rint(x).toInt()

    fun roundIntF(x: Float): Int = Math.rint(x.toDouble()).toInt()

    /** numpy-style linear percentile on an unsorted array. q in [0, 100]. */
    fun percentile(values: FloatArray, q: Double): Double {
        if (values.isEmpty()) return 0.0
        val sorted = values.clone()
        sorted.sort()
        val n = sorted.size
        val pos = (n - 1) * (q / 100.0)
        val lo = kotlin.math.floor(pos).toInt().coerceIn(0, n - 1)
        val hi = kotlin.math.ceil(pos).toInt().coerceIn(0, n - 1)
        if (lo == hi) return sorted[lo].toDouble()
        val frac = pos - lo
        return sorted[lo] * (1.0 - frac) + sorted[hi] * frac
    }

    fun median(values: FloatArray): Double = percentile(values, 50.0)

    /** numpy std with ddof=0. */
    fun std(values: FloatArray): Double {
        if (values.isEmpty()) return 0.0
        var sum = 0.0
        for (v in values) sum += v
        val mean = sum / values.size
        var acc = 0.0
        for (v in values) {
            val d = v - mean
            acc += d * d
        }
        return kotlin.math.sqrt(acc / values.size)
    }
}
