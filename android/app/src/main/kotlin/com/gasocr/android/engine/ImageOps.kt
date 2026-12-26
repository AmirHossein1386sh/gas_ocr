package com.gasocr.android.engine

import org.opencv.core.Core
import org.opencv.core.CvType
import org.opencv.core.Mat
import org.opencv.core.Rect
import org.opencv.core.Size
import org.opencv.imgcodecs.Imgcodecs
import org.opencv.imgproc.Imgproc
import java.nio.charset.StandardCharsets

data class CropResult(
    val kind: String,
    val image: Mat,
    val boxXyxy: IntArray, // X1,Y1,X2,Y2
    val detBoxXyxy: DoubleArray,
    val padX: Double,
    val padY: Double,
)

data class Detection(
    val clsId: Int,
    val name: String,
    val conf: Float,
    val xyxy: DoubleArray, // x1,y1,x2,y2
)

object ImageOps {
    fun bgr3(src: Mat): Mat {
        if (src.channels() == 3) return src
        val dst = Mat()
        when (src.channels()) {
            1 -> Imgproc.cvtColor(src, dst, Imgproc.COLOR_GRAY2BGR)
            4 -> Imgproc.cvtColor(src, dst, Imgproc.COLOR_BGRA2BGR)
            else -> src.copyTo(dst)
        }
        return dst
    }

    /** Decode bytes exactly like the reference pipeline: EXIF transpose, RGB->BGR uint8. */
    fun decodeAndApplyExif(bytes: ByteArray): Mat {
        val buf = Mat(1, bytes.size, CvType.CV_8UC1)
        buf.put(0, 0, bytes)
        val decoded = Imgcodecs.imdecode(buf, Imgcodecs.IMREAD_COLOR)
        buf.release()
        if (decoded.empty()) throw IllegalArgumentException("could not decode image")
        val orientation = ExifOrientation.read(bytes)
        return applyExifOrientation(decoded, orientation)
    }

    fun applyExifOrientation(src: Mat, orientation: Int): Mat {
        if (orientation !in 2..8) return src
        val out = Mat()
        when (orientation) {
            2 -> Core.flip(src, out, 1)
            3 -> Core.rotate(src, out, Core.ROTATE_180)
            4 -> Core.flip(src, out, 0)
            5 -> Core.transpose(src, out)
            6 -> Core.rotate(src, out, Core.ROTATE_90_CLOCKWISE)
            7 -> {
                val t = Mat()
                Core.transpose(src, t)
                Core.flip(t, out, -1)
                t.release()
            }
            8 -> Core.rotate(src, out, Core.ROTATE_90_COUNTERCLOCKWISE)
            else -> src.copyTo(out)
        }
        src.release()
        return out
    }

    fun rotateCorrect(img: Mat, kIn: Int): Mat {
        val k = ((kIn % 4) + 4) % 4
        if (k == 0) return img.clone()
        val out = Mat()
        when (k) {
            1 -> Core.rotate(img, out, Core.ROTATE_90_COUNTERCLOCKWISE)
            2 -> Core.rotate(img, out, Core.ROTATE_180)
            else -> Core.rotate(img, out, Core.ROTATE_90_CLOCKWISE)
        }
        return out
    }

    fun rotateClockwise(img: Mat, kIn: Int): Mat {
        val k = ((kIn % 4) + 4) % 4
        if (k == 0) return img.clone()
        val out = Mat()
        when (k) {
            1 -> Core.rotate(img, out, Core.ROTATE_90_CLOCKWISE)
            2 -> Core.rotate(img, out, Core.ROTATE_180)
            else -> Core.rotate(img, out, Core.ROTATE_90_COUNTERCLOCKWISE)
        }
        return out
    }

    fun paddedCrop(
        img: Mat,
        box: DoubleArray,
        padXFrac: Double,
        padYFrac: Double,
        kind: String = "",
    ): CropResult {
        val h = img.rows()
        val w = img.cols()
        val x1 = box[0]
        val y1 = box[1]
        val x2 = box[2]
        val y2 = box[3]
        val bw = maxOf(1.0, x2 - x1)
        val bh = maxOf(1.0, y2 - y1)
        val px = padXFrac * bw
        val py = padYFrac * bh
        var X1 = maxOf(0, PyMath.roundInt(x1 - px))
        var Y1 = maxOf(0, PyMath.roundInt(y1 - py))
        var X2 = minOf(w, PyMath.roundInt(x2 + px))
        var Y2 = minOf(h, PyMath.roundInt(y2 + py))
        if (X2 - X1 < 2) X2 = minOf(w, X1 + 2)
        if (Y2 - Y1 < 2) Y2 = minOf(h, Y1 + 2)
        val crop = img.submat(Rect(X1, Y1, maxOf(0, X2 - X1), maxOf(0, Y2 - Y1))).clone()
        return CropResult(kind, crop, intArrayOf(X1, Y1, X2, Y2), box, px, py)
    }

    /** Aspect-preserving letterbox (used by orientation model). rgb: CV_8UC3 RGB image. */
    fun letterboxRgb(rgb: Mat, imgsz: Int, fill: Int = 114): Mat {
        val h = rgb.rows()
        val w = rgb.cols()
        if (h <= 0 || w <= 0) return Mat(imgsz, imgsz, CvType.CV_8UC3, org.opencv.core.Scalar(fill.toDouble(), fill.toDouble(), fill.toDouble()))
        val scale = minOf(imgsz.toDouble() / w, imgsz.toDouble() / h)
        var nw = maxOf(1, PyMath.roundInt(w * scale))
        var nh = maxOf(1, PyMath.roundInt(h * scale))
        nw = minOf(imgsz, nw)
        nh = minOf(imgsz, nh)
        val interp = if (scale < 1.0) Imgproc.INTER_AREA else Imgproc.INTER_LINEAR
        val resized = Mat()
        Imgproc.resize(rgb, resized, Size(nw.toDouble(), nh.toDouble()), 0.0, 0.0, interp)
        val canvas = Mat(imgsz, imgsz, CvType.CV_8UC3, org.opencv.core.Scalar(fill.toDouble(), fill.toDouble(), fill.toDouble()))
        val x0 = (imgsz - nw) / 2
        val y0 = (imgsz - nh) / 2
        resized.copyTo(canvas.submat(Rect(x0, y0, nw, nh)))
        resized.release()
        return canvas
    }

    /** Convert an interleaved 3-channel uint8 RGB/BGR Mat to normalized CHW FloatArray. */
    fun toCHW(mat: Mat, mean: Double, scale: Double): FloatArray {
        val h = mat.rows()
        val w = mat.cols()
        val n = h * w
        val bytes = ByteArray(n * 3)
        mat.get(0, 0, bytes)
        val out = FloatArray(3 * n)
        val inv = scale
        for (i in 0 until n) {
            val o = i * 3
            out[i] = ((bytes[o].toInt() and 0xFF) * inv - mean).toFloat()
            out[n + i] = ((bytes[o + 1].toInt() and 0xFF) * inv - mean).toFloat()
            out[2 * n + i] = ((bytes[o + 2].toInt() and 0xFF) * inv - mean).toFloat()
        }
        return out
    }
}

/** Pure-Kotlin EXIF orientation reader for JPEG APP1/TIFF (orientation tag 0x0112). */
object ExifOrientation {
    fun read(bytes: ByteArray): Int {
        try {
            if (bytes.size < 4 || (bytes[0].toInt() and 0xFF) != 0xFF || (bytes[1].toInt() and 0xFF) != 0xD8) return 1
            var pos = 2
            while (pos + 4 <= bytes.size) {
                if ((bytes[pos].toInt() and 0xFF) != 0xFF) { pos++; continue }
                var marker = bytes[pos + 1].toInt() and 0xFF
                pos += 2
                while (marker == 0xFF && pos < bytes.size) { marker = bytes[pos].toInt() and 0xFF; pos++ }
                if (marker == 0xD9 || marker == 0xDA) break
                if (pos + 2 > bytes.size) break
                val len = ((bytes[pos].toInt() and 0xFF) shl 8) or (bytes[pos + 1].toInt() and 0xFF)
                if (len < 2 || pos + len > bytes.size) break
                if (marker == 0xE1) {
                    val start = pos + 2
                    if (len >= 8 && String(bytes, start, 6, StandardCharsets.US_ASCII) == "Exif\u0000\u0000") {
                        val o = readTiffOrientation(bytes, start + 6, pos + len)
                        if (o in 1..8) return o
                    }
                }
                pos += len
            }
        } catch (_: Exception) {
            // fall through
        }
        return 1
    }

    private fun readTiffOrientation(b: ByteArray, tiff: Int, end: Int): Int {
        if (tiff + 8 > end) return 1
        val little = b[tiff].toInt() == 0x49 && b[tiff + 1].toInt() == 0x49
        fun u16(off: Int): Int {
            val a = b[off].toInt() and 0xFF
            val c = b[off + 1].toInt() and 0xFF
            return if (little) a or (c shl 8) else (a shl 8) or c
        }
        fun u32(off: Int): Long {
            val v0 = b[off].toLong() and 0xFF
            val v1 = b[off + 1].toLong() and 0xFF
            val v2 = b[off + 2].toLong() and 0xFF
            val v3 = b[off + 3].toLong() and 0xFF
            return if (little) v0 or (v1 shl 8) or (v2 shl 16) or (v3 shl 24) else (v0 shl 24) or (v1 shl 16) or (v2 shl 8) or v3
        }
        if (u16(tiff + 2) != 42) return 1
        val ifd = tiff + u32(tiff + 4).toInt()
        if (ifd + 2 > end) return 1
        val count = u16(ifd)
        for (i in 0 until count) {
            val e = ifd + 2 + i * 12
            if (e + 12 > end) break
            if (u16(e) == 0x0112) {
                // SHORT count 1: value in first two bytes of value field.
                return u16(e + 8)
            }
        }
        return 1
    }
}
