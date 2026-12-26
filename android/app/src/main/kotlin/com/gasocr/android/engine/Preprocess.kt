package com.gasocr.android.engine

import org.opencv.core.Core
import org.opencv.core.CvType
import org.opencv.core.Mat
import org.opencv.core.Size
import org.opencv.imgproc.Imgproc
import kotlin.math.pow

data class VariantOps(val flag: String, val ops: List<String>)

object Preprocess {
    private fun gamma(img: Mat, gamma: Double): Mat {
        val g = maxOf(1e-3, gamma)
        val table = ByteArray(256)
        for (i in 0..255) {
            // numpy astype(uint8) truncates toward zero
            table[i] = (((i / 255.0).pow(g)) * 255.0).toInt().coerceIn(0, 255).toByte()
        }
        val lut = Mat(1, 256, CvType.CV_8UC1)
        lut.put(0, 0, table)
        val out = Mat()
        if (img.channels() == 1) {
            Core.LUT(img, lut, out)
        } else {
            val ch = ArrayList<Mat>()
            Core.split(img, ch)
            val outCh = ArrayList<Mat>()
            for (c in ch) {
                val o = Mat()
                Core.LUT(c, lut, o)
                outCh.add(o)
                c.release()
            }
            Core.merge(outCh, out)
            outCh.forEach { it.release() }
        }
        lut.release()
        return out
    }

    private fun clahe(img: Mat, clip: Double, grid: Int = 8): Mat {
        val c = Imgproc.createCLAHE(clip, Size(grid.toDouble(), grid.toDouble()))
        if (img.channels() == 1) {
            val out = Mat()
            c.apply(img, out)
            return out
        }
        val lab = Mat()
        Imgproc.cvtColor(img, lab, Imgproc.COLOR_BGR2Lab)
        val ch = ArrayList<Mat>()
        Core.split(lab, ch)
        val l = Mat()
        c.apply(ch[0], l)
        ch[0].release()
        val merged = Mat()
        Core.merge(listOf(l, ch[1], ch[2]), merged)
        l.release()
        ch[1].release(); ch[2].release()
        val out = Mat()
        Imgproc.cvtColor(merged, out, Imgproc.COLOR_Lab2BGR)
        lab.release(); merged.release()
        return out
    }

    private fun bilateral(img: Mat, dIn: Double): Mat {
        var d = PyMath.roundInt(dIn)
        if (d % 2 == 0) d += 1
        d = maxOf(3, d)
        val out = Mat()
        Imgproc.bilateralFilter(img, out, d, 35.0, 35.0)
        return out
    }

    private fun unsharp(img: Mat, amount: Double, sigma: Double): Mat {
        val blur = Mat()
        Imgproc.GaussianBlur(img, blur, Size(0.0, 0.0), sigma)
        val out = Mat()
        Core.addWeighted(img, 1.0 + amount, blur, -amount, 0.0, out)
        blur.release()
        return out
    }

    private fun grayscale(img: Mat): Mat {
        if (img.channels() == 1) return img.clone()
        val out = Mat()
        Imgproc.cvtColor(img, out, Imgproc.COLOR_BGR2GRAY)
        return out
    }

    fun applyOps(img: Mat, ops: List<String>): Mat {
        var cur = img
        var owned = false
        for (op in ops) {
            val parts = op.split(':')
            val name = parts[0]
            val vals = parts.drop(1).map { it.toDouble() }
            val next: Mat = when (name) {
                "gamma" -> gamma(cur, vals[0])
                "clahe" -> clahe(cur, if (vals.isNotEmpty()) vals[0] else 2.0)
                "bilateral" -> bilateral(cur, if (vals.isNotEmpty()) vals[0] else 5.0)
                "unsharp" -> unsharp(cur, if (vals.isNotEmpty()) vals[0] else 1.2, if (vals.size > 1) vals[1] else 1.5)
                "grayscale" -> grayscale(cur)
                "none" -> cur.clone()
                else -> throw IllegalArgumentException("unknown preprocessing op: $op")
            }
            if (owned) cur.release()
            cur = next
            owned = true
        }
        return if (owned) cur else img.clone()
    }

    fun upscaleToMinSide(img: Mat, minSide: Int, maxFactor: Double = 3.0): Pair<Mat, Double> {
        val h = img.rows()
        val w = img.cols()
        val short = minOf(h, w)
        if (short <= 0 || short >= minSide) return Pair(img, 1.0)
        val factor = minOf(maxFactor, minSide.toDouble() / short)
        if (factor <= 1.01) return Pair(img, 1.0)
        val out = Mat()
        Imgproc.resize(
            img, out,
            Size(maxOf(1, PyMath.roundInt(w * factor)).toDouble(), maxOf(1, PyMath.roundInt(h * factor)).toDouble()),
            0.0, 0.0, Imgproc.INTER_CUBIC,
        )
        return Pair(out, factor)
    }

    fun flagOps(flags: List<String>, mapping: Map<String, List<String>>, limit: Int = 2): List<VariantOps> {
        val order = listOf("dark", "bright", "low_contrast", "noisy", "blurry", "glare")
        val out = ArrayList<VariantOps>()
        for (flag in order) {
            if (flag in flags && mapping.containsKey(flag)) {
                out.add(VariantOps(flag, mapping[flag]!!))
                if (out.size >= limit) break
            }
        }
        return out
    }

    fun rescueOps(quality: QualityResult, cfg: EngineConfig): VariantOps? {
        val groups = flagOps(quality.flags, cfg.opsMap("preprocess.rescue_ops"), 1)
        if (groups.isEmpty()) return null
        val g = groups[0]
        if (g.flag == "blurry") return null
        return g
    }

    fun cropVariantOps(quality: QualityResult, cfg: EngineConfig, kind: String): List<VariantOps> {
        var groups = flagOps(quality.flags, cfg.opsMap("preprocess.crop_ops"), 2)
        if (groups.isEmpty()) groups = listOf(VariantOps("generic", listOf("clahe:1.8")))
        if (kind == "serial") groups = groups + VariantOps("gray_clahe", listOf("grayscale", "clahe:2.0"))
        return groups
    }

    fun opsFromVariant(variant: String): List<String> =
        variant.split('|').filter { it.isNotEmpty() && it != "raw" }
}
