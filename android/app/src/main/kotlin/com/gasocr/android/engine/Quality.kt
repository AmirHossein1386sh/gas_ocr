package com.gasocr.android.engine

import org.json.JSONArray
import org.json.JSONObject
import org.opencv.core.Core
import org.opencv.core.CvType
import org.opencv.core.Mat
import org.opencv.core.Size
import org.opencv.imgproc.Imgproc

data class QualityResult(
    val overall: String,
    val flags: List<String>,
    val severity: Int,
    val metrics: JSONObject,
) {
    fun toJson(): JSONObject {
        val o = JSONObject()
        o.put("overall", overall)
        o.put("flags", JSONArray(flags))
        o.put("severity", severity)
        o.put("metrics", metrics)
        return o
    }
}

/** Port of quality.py: exposure, contrast, blur, noise and glare metrics. */
object Quality {
    fun analyzeQuality(imgIn: Mat, cfg: EngineConfig, analyseSide: Int = 640): QualityResult {
        val img = ImageOps.bgr3(imgIn)
        val h = img.rows()
        val w = img.cols()
        var owned: Mat? = null
        val small: Mat = if (maxOf(h, w) > analyseSide) {
            val scale = analyseSide.toDouble() / maxOf(h, w).toDouble()
            val nw = maxOf(1, PyMath.roundInt(w * scale))
            val nh = maxOf(1, PyMath.roundInt(h * scale))
            val out = Mat()
            Imgproc.resize(img, out, Size(nw.toDouble(), nh.toDouble()), 0.0, 0.0, Imgproc.INTER_AREA)
            owned = out
            out
        } else img

        val lab = Mat()
        Imgproc.cvtColor(small, lab, Imgproc.COLOR_BGR2Lab)
        val hsv = Mat()
        Imgproc.cvtColor(small, hsv, Imgproc.COLOR_BGR2HSV)
        val labCh = ArrayList<Mat>()
        Core.split(lab, labCh)
        val lF = Mat()
        labCh[0].convertTo(lF, CvType.CV_32F, 1.0 / 255.0)
        val hsvCh = ArrayList<Mat>()
        Core.split(hsv, hsvCh)
        val sF = Mat()
        val vF = Mat()
        hsvCh[1].convertTo(sF, CvType.CV_32F, 1.0 / 255.0)
        hsvCh[2].convertTo(vF, CvType.CV_32F, 1.0 / 255.0)

        val n = lF.rows() * lF.cols()
        val lv = FloatArray(n)
        lF.get(0, 0, lv)
        val sv = FloatArray(n)
        sF.get(0, 0, sv)
        val vv = FloatArray(n)
        vF.get(0, 0, vv)

        var sum = 0.0
        for (x in lv) sum += x.toDouble()
        val mean = sum / n
        val median = PyMath.median(lv)
        var acc = 0.0
        for (x in lv) {
            val d = x - mean
            acc += d * d
        }
        val std = kotlin.math.sqrt(acc / n)
        val p5 = PyMath.percentile(lv, 5.0)
        val p95 = PyMath.percentile(lv, 95.0)
        val p98 = PyMath.percentile(lv, 98.0)

        // gray_u8 = (l * 255.0).astype(uint8) -> truncation toward zero.
        val gray = Mat(lF.rows(), lF.cols(), CvType.CV_8UC1)
        val grayBytes = ByteArray(n)
        val grayFloats = FloatArray(n)
        for (i in 0 until n) {
            val g = (lv[i] * 255.0f).toInt().coerceIn(0, 255)
            grayBytes[i] = g.toByte()
            grayFloats[i] = g.toFloat()
        }
        gray.put(0, 0, grayBytes)
        val lap = Mat()
        Imgproc.Laplacian(gray, lap, CvType.CV_32F, 3, 1.0, 0.0, Core.BORDER_DEFAULT)
        val lapVar = variance(lap)

        val gx = Mat()
        val gy = Mat()
        Imgproc.Sobel(lF, gx, CvType.CV_32F, 1, 0, 3, 1.0, 0.0, Core.BORDER_DEFAULT)
        Imgproc.Sobel(lF, gy, CvType.CV_32F, 0, 1, 3, 1.0, 0.0, Core.BORDER_DEFAULT)
        val gxv = FloatArray(n)
        val gyv = FloatArray(n)
        gx.get(0, 0, gxv)
        gy.get(0, 0, gyv)
        var tsum = 0.0
        for (i in 0 until n) tsum += (gxv[i] * gxv[i] + gyv[i] * gyv[i]).toDouble()
        val tenengrad = (tsum / n) * 1000.0

        val blur = Mat()
        Imgproc.GaussianBlur(lF, blur, Size(0.0, 0.0), 1.2)
        val bv = FloatArray(n)
        blur.get(0, 0, bv)
        val res = FloatArray(n)
        for (i in 0 until n) res[i] = lv[i] - bv[i]
        val medRes = PyMath.median(res)
        val absDev = FloatArray(n)
        for (i in 0 until n) absDev[i] = kotlin.math.abs(res[i] - medRes).toFloat()
        val noiseSigma = 1.4826 * PyMath.median(absDev)

        var glare = 0
        var dark = 0
        var bright = 0
        var saturated = 0
        for (i in 0 until n) {
            val v = vv[i]
            val s = sv[i]
            val l = lv[i]
            if (v >= 0.97f && s <= 0.12f) glare++
            if (l <= 0.06f) dark++
            if (l >= 0.97f) bright++
            if (l >= 0.98f) saturated++
        }
        val glareFrac = glare.toDouble() / n
        val darkFrac = dark.toDouble() / n
        val brightFrac = bright.toDouble() / n
        val saturatedFrac = saturated.toDouble() / n

        val flags = ArrayList<String>()
        if (mean < cfg.d("quality.dark_mean_max", 0.30) || median < cfg.d("quality.dark_median_max", 0.28)) flags.add("dark")
        if (mean > cfg.d("quality.bright_mean_min", 0.76) || (p98 >= cfg.d("quality.bright_p98_min", 0.985) && saturatedFrac >= cfg.d("quality.bright_sat_frac_min", 0.45))) flags.add("bright")
        if (std < cfg.d("quality.low_contrast_std_min", 0.115)) flags.add("low_contrast")
        if (lapVar < cfg.d("quality.blur_lap_var_min", 55.0)) flags.add("blurry")
        if (noiseSigma > cfg.d("quality.noisy_sigma_max", 0.060)) flags.add("noisy")
        if (glareFrac > cfg.d("quality.glare_frac_max", 0.020)) flags.add("glare")
        if (minOf(h, w) < cfg.i("quality.low_res_short_min", 420)) flags.add("low_res")

        val hard = setOf("dark", "bright", "glare", "low_res")
        val overall = when {
            flags.isEmpty() -> "good"
            flags.any { it in hard } -> "poor"
            else -> "fair"
        }
        val heavy = setOf("dark", "bright", "glare", "low_res", "blurry", "noisy")
        val severity = flags.count { it in heavy }

        val metrics = JSONObject()
        metrics.put("width", w)
        metrics.put("height", h)
        for ((k, v) in listOf(
            "luma_mean" to mean, "luma_median" to median, "luma_std" to std,
            "p5" to p5, "p95" to p95, "p98" to p98,
            "lap_var" to lapVar, "tenengrad" to tenengrad, "noise_sigma" to noiseSigma,
            "glare_frac" to glareFrac, "dark_frac" to darkFrac, "bright_frac" to brightFrac,
            "saturated_frac" to saturatedFrac,
        )) {
            metrics.put(k, PyMath.round(v, 5))
        }

        // release temporaries
        if (owned != null) owned.release()
        lab.release(); hsv.release(); lF.release(); sF.release(); vF.release()
        labCh.forEach { it.release() }
        hsvCh.forEach { it.release() }
        gray.release(); lap.release(); gx.release(); gy.release(); blur.release()
        return QualityResult(overall, flags, severity, metrics)
    }

    private fun variance(m: Mat): Double {
        val n = m.rows() * m.cols()
        val v = FloatArray(n)
        m.get(0, 0, v)
        var sum = 0.0
        for (x in v) sum += x.toDouble()
        val mean = sum / n
        var acc = 0.0
        for (x in v) {
            val d = x - mean
            acc += d * d
        }
        return acc / n
    }
}
