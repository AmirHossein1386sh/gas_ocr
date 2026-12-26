package com.gasocr.android.engine

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import org.json.JSONArray
import org.opencv.core.Core
import org.opencv.core.CvType
import org.opencv.core.Mat
import org.opencv.core.Rect
import org.opencv.core.Scalar
import org.opencv.core.Size
import org.opencv.imgproc.Imgproc
import java.nio.FloatBuffer
import kotlin.math.abs
import kotlin.math.ceil
import kotlin.math.exp
import kotlin.math.ln

class OrtSupport {
    val env: OrtEnvironment = OrtEnvironment.getEnvironment()

    fun sessionOptions(intraThreads: Int = 0, interThreads: Int = 0): OrtSession.SessionOptions {
        val so = OrtSession.SessionOptions()
        if (intraThreads > 0) so.setIntraOpNumThreads(intraThreads)
        if (interThreads > 0) so.setInterOpNumThreads(interThreads)
        so.setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT)
        return so
    }

    fun floatTensor(data: FloatArray, shape: LongArray): OnnxTensor =
        OnnxTensor.createTensor(env, FloatBuffer.wrap(data), shape)
}

// ------------------------------------------------------------------ detector
class Detector(
    modelPath: String,
    private val ort: OrtSupport,
    val imgsz: Int = 960,
    val confThreshold: Float = 0.25f,
    val iouThreshold: Float = 0.70f,
    intraThreads: Int = 0,
    interThreads: Int = 0,
) {
    private val session: OrtSession
    private val inputName: String
    private val outputName: String

    init {
        val so = ort.sessionOptions(intraThreads, interThreads)
        session = ort.env.createSession(modelPath, so)
        so.close()
        inputName = session.inputNames.first()
        outputName = session.outputNames.first()
    }

    fun close() {
        session.close()
    }

    private fun letterbox(img: Mat): Pair<Mat, DoubleArray> {
        val h = img.rows()
        val w = img.cols()
        val r = minOf(imgsz.toDouble() / h, imgsz.toDouble() / w)
        val nw = maxOf(1, PyMath.roundInt(w * r))
        val nh = maxOf(1, PyMath.roundInt(h * r))
        val resized = Mat()
        Imgproc.resize(img, resized, Size(nw.toDouble(), nh.toDouble()), 0.0, 0.0, Imgproc.INTER_LINEAR)
        val dw = imgsz - nw
        val dh = imgsz - nh
        val left = PyMath.roundInt(dw / 2.0 - 0.1)
        val top = PyMath.roundInt(dh / 2.0 - 0.1)
        val canvas = Mat(imgsz, imgsz, CvType.CV_8UC3, Scalar(114.0, 114.0, 114.0))
        resized.copyTo(canvas.submat(Rect(left, top, nw, nh)))
        resized.release()
        // geo: scale, pad_x, pad_y, orig_w, orig_h
        return Pair(canvas, doubleArrayOf(r, left.toDouble(), top.toDouble(), w.toDouble(), h.toDouble()))
    }

    fun detect(img: Mat, conf: Float? = null): List<Detection> {
        val bgr = ImageOps.bgr3(img)
        val (canvas, geo) = letterbox(bgr)
        val rgb = Mat()
        Imgproc.cvtColor(canvas, rgb, Imgproc.COLOR_BGR2RGB)
        canvas.release()
        val chw = ImageOps.toCHW(rgb, 0.0, 1.0 / 255.0)
        rgb.release()
        val tensor = ort.floatTensor(chw, longArrayOf(1, 3, imgsz.toLong(), imgsz.toLong()))
        val results = session.run(mapOf(inputName to tensor))
        val outTensor = results.get(0) as OnnxTensor
        val raw = outTensor.value as Array<Array<FloatArray>> // [1][6][N]
        val res = decode(raw[0], geo, conf ?: confThreshold)
        results.close()
        tensor.close()
        return res
    }

    private fun decode(raw: Array<FloatArray>, geo: DoubleArray, conf: Float): List<Detection> {
        val n = raw[0].size
        // The reference decode does box math in float32 (numpy); keep float ops
        // so rounding at 2 decimals matches the Python oracle exactly.
        val scaleF = geo[0].toFloat()
        val padX = geo[1].toFloat()
        val padY = geo[2].toFloat()
        val ow = geo[3].toFloat()
        val oh = geo[4].toFloat()
        val out = ArrayList<Detection>()
        for (cid in 0 until 2) {
            val ch = 4 + cid
            // gather above-threshold indices preserving original order
            var cnt = 0
            for (j in 0 until n) if (raw[ch][j] >= conf) cnt++
            if (cnt == 0) continue
            val idx = IntArray(cnt)
            val scores = FloatArray(cnt)
            val boxes = Array(cnt) { DoubleArray(4) }
            var k = 0
            for (j in 0 until n) {
                val sc = raw[ch][j]
                if (sc < conf) continue
                idx[k] = j
                scores[k] = sc
                val cx = raw[0][j]
                val cy = raw[1][j]
                val bw = raw[2][j]
                val bh = raw[3][j]
                val x1 = (cx - bw / 2.0f - padX) / scaleF
                val y1 = (cy - bh / 2.0f - padY) / scaleF
                val x2 = (cx + bw / 2.0f - padX) / scaleF
                val y2 = (cy + bh / 2.0f - padY) / scaleF
                boxes[k][0] = x1.coerceIn(0f, ow).toDouble()
                boxes[k][1] = y1.coerceIn(0f, oh).toDouble()
                boxes[k][2] = x2.coerceIn(0f, ow).toDouble()
                boxes[k][3] = y2.coerceIn(0f, oh).toDouble()
                k++
            }
            val keep = nmsIndices(boxes, scores, iouThreshold.toDouble())
            if (keep.isEmpty()) continue
            val best = keep[0]
            val bx = boxes[best]
            if (bx[2] - bx[0] < 1.5 || bx[3] - bx[1] < 1.5) continue
            out.add(Detection(cid, CLASS_NAMES[cid], scores[best], bx))
        }
        out.sortByDescending { it.conf }
        return out
    }

    companion object {
        val CLASS_NAMES = arrayOf("display", "serial")

        fun nmsIndices(boxes: Array<DoubleArray>, scores: FloatArray, iouThreshold: Double): IntArray {
            if (boxes.isEmpty()) return IntArray(0)
            val n = boxes.size
            val areas = DoubleArray(n)
            for (i in 0 until n) {
                areas[i] = maxOf(0.0, boxes[i][2] - boxes[i][0]) * maxOf(0.0, boxes[i][3] - boxes[i][1])
            }
            // argsort ascending then reverse (descending score)
            val order = (0 until n).sortedWith(compareBy<Int> { scores[it] }).reversed().toMutableList()
            val keep = ArrayList<Int>()
            while (order.isNotEmpty()) {
                val i = order[0]
                keep.add(i)
                if (order.size == 1) break
                val rest = ArrayList<Int>()
                for (pos in 1 until order.size) {
                    val j = order[pos]
                    val xx1 = maxOf(boxes[i][0], boxes[j][0])
                    val yy1 = maxOf(boxes[i][1], boxes[j][1])
                    val xx2 = minOf(boxes[i][2], boxes[j][2])
                    val yy2 = minOf(boxes[i][3], boxes[j][3])
                    val inter = maxOf(0.0, xx2 - xx1) * maxOf(0.0, yy2 - yy1)
                    val union = areas[i] + areas[j] - inter
                    val iou = inter / maxOf(union, 1e-9)
                    if (iou <= iouThreshold) rest.add(j)
                }
                order.clear()
                order.addAll(rest)
            }
            return keep.toIntArray()
        }
    }
}

// --------------------------------------------------------------- orientation
data class OrientationInfo(
    val k: Int,
    val confidence: Double,
    val margin: Double,
    val probs: DoubleArray,
    val temperature: Double,
) {
    val degrees: Int get() = k * 90
    fun roundedProbs(): JSONArray = JSONArray().apply { for (p in probs) put(PyMath.round(p, 5)) }
}

class OrientationClassifier(
    modelPath: String,
    private val ort: OrtSupport,
    var imgsz: Int = 256,
    var inputName: String = "images",
    temperature: Double = 0.4,
    intraThreads: Int = 0,
) {
    private val session: OrtSession
    private val outputName: String
    val temperature: Double = temperature

    init {
        val so = ort.sessionOptions(intraThreads, 0)
        session = ort.env.createSession(modelPath, so)
        so.close()
        inputName = session.inputNames.first()
        outputName = session.outputNames.first()
    }

    fun close() {
        session.close()
    }

    fun preprocess(img: Mat): FloatArray {
        val bgr = ImageOps.bgr3(img)
        val rgb = Mat()
        Imgproc.cvtColor(bgr, rgb, Imgproc.COLOR_BGR2RGB)
        val lb = ImageOps.letterboxRgb(rgb, imgsz, 114)
        rgb.release()
        // (x/255 - 0.5)/0.5 == x*(2/255) - 1
        val chw = ImageOps.toCHW(lb, 1.0, 2.0 / 255.0)
        lb.release()
        return chw
    }

    fun probabilitiesFromLogits(logits: DoubleArray): DoubleArray {
        val t = maxOf(1e-6, temperature)
        val z = DoubleArray(4) { logits[it] / t }
        val mx = z.max()
        var sum = 0.0
        for (i in 0 until 4) {
            z[i] = exp(z[i] - mx)
            sum += z[i]
        }
        for (i in 0 until 4) z[i] /= sum
        return z
    }

    fun classifyBgr(img: Mat): OrientationInfo {
        val x = preprocess(img)
        val tensor = ort.floatTensor(x, longArrayOf(1, 3, imgsz.toLong(), imgsz.toLong()))
        val results = session.run(mapOf(inputName to tensor))
        val outTensor = results.get(0) as OnnxTensor
        val logits = (outTensor.value as Array<FloatArray>)[0]
        val ld = DoubleArray(4) { logits[it].toDouble() }
        results.close()
        tensor.close()
        val probs = probabilitiesFromLogits(ld)
        var k = 0
        for (i in 1 until 4) if (probs[i] > probs[k]) k = i
        val sorted = probs.sortedDescending()
        return OrientationInfo(k, probs[k], sorted[0] - sorted[1], probs, temperature)
    }

    /** Per-image softmax, returns N x 4 probabilities. */
    fun probabilitiesBatch(bgrImgs: List<Mat>): Array<DoubleArray> {
        return Array(bgrImgs.size) { i -> classifyBgr(bgrImgs[i]).probs }
    }

    companion object {
        /** Exact 4-rotation TTA averaging in the original image frame. */
        fun ttaAverage(perRotationProbs: Array<DoubleArray>): DoubleArray {
            val q = DoubleArray(4)
            for (j in 0 until 4) {
                for (k in 0 until 4) {
                    q[k] += perRotationProbs[j][(k + j) % 4]
                }
            }
            for (k in 0 until 4) q[k] /= 4.0
            val total = q.sum()
            if (total <= 0) return doubleArrayOf(0.25, 0.25, 0.25, 0.25)
            for (k in 0 until 4) q[k] /= total
            return q
        }
    }
}

// ------------------------------------------------------------------ slot CNN
data class SlotPred(
    val state: String,
    val stateIdx: Int,
    val stateConf: Double,
    val stateProbs: DoubleArray,
    val digit: Int,
    val digitConf: Double,
    val digitProbs: DoubleArray,
    val pair: Int,
    val pairConf: Double,
    val pairProbs: DoubleArray,
    val alignedDigitConf: Double,
    val transitionPairConf: Double,
) {
    val digitStr: String get() = digit.toString()
    val pairStr: String get() = pair.toString()
}

class SlotCnn(
    modelPath: String,
    private val ort: OrtSupport,
    private val temperature: Map<String, Double> = mapOf("state" to 0.75, "digit" to 1.0, "pair" to 0.95),
    intraThreads: Int = 0,
) {
    private val session: OrtSession
    private val inputName: String
    val available: Boolean = true

    init {
        val so = ort.sessionOptions(intraThreads, 0)
        session = ort.env.createSession(modelPath, so)
        so.close()
        inputName = session.inputNames.first()
    }

    fun close() {
        session.close()
    }

    companion object {
        const val CROP_H = 48
        const val CROP_W = 40
        val STATES = arrayOf("aligned", "transition", "unreadable")

        fun preprocessSlot(slot: Mat): FloatArray {
            val gray: Mat = when (slot.channels()) {
                1 -> slot
                4 -> {
                    val tmp = Mat()
                    Imgproc.cvtColor(slot, tmp, Imgproc.COLOR_BGRA2GRAY)
                    tmp
                }
                else -> {
                    val tmp = Mat()
                    Imgproc.cvtColor(slot, tmp, Imgproc.COLOR_BGR2GRAY)
                    tmp
                }
            }
            val resized = Mat()
            Imgproc.resize(gray, resized, Size(CROP_W.toDouble(), CROP_H.toDouble()), 0.0, 0.0, Imgproc.INTER_AREA)
            if (gray !== slot) gray.release()
            val bytes = ByteArray(CROP_H * CROP_W)
            resized.get(0, 0, bytes)
            resized.release()
            val f = FloatArray(CROP_H * CROP_W)
            var sum = 0.0
            for (i in f.indices) {
                val v = (bytes[i].toInt() and 0xFF) / 255.0f
                f[i] = v
                sum += v.toDouble()
            }
            val mean = (sum / f.size).toFloat()
            var acc = 0.0
            for (v in f) {
                val d = (v - mean).toDouble()
                acc += d * d
            }
            val std = kotlin.math.sqrt(acc / f.size).toFloat()
            val denom = std + 0.06f
            val out = FloatArray(f.size)
            for (i in f.indices) {
                out[i] = ((f[i] - mean) / denom).coerceIn(-4.0f, 4.0f)
            }
            return out
        }

        fun softmax(logits: DoubleArray, temperature: Double): DoubleArray {
            val t = maxOf(1e-6, temperature)
            val z = DoubleArray(logits.size) { logits[it] / t }
            val mx = z.max()
            var sum = 0.0
            for (i in z.indices) {
                z[i] = exp(z[i] - mx)
                sum += z[i]
            }
            for (i in z.indices) z[i] /= sum
            return z
        }
    }

    fun classifyBatch(slots: List<Mat>): List<SlotPred> {
        if (slots.isEmpty()) return emptyList()
        val batch = slots.size
        val data = FloatArray(batch * CROP_H * CROP_W)
        for (b in 0 until batch) {
            val p = preprocessSlot(slots[b])
            System.arraycopy(p, 0, data, b * CROP_H * CROP_W, p.size)
        }
        val tensor = ort.floatTensor(data, longArrayOf(batch.toLong(), 1, CROP_H.toLong(), CROP_W.toLong()))
        val results = session.run(mapOf(inputName to tensor))
        // Outputs are named state, digit, pair; locate by output name order from session.
        val outNames = session.outputNames.toList()
        val stateTensor = results.get(outNames.indexOf("state")) as OnnxTensor
        val digitTensor = results.get(outNames.indexOf("digit")) as OnnxTensor
        val pairTensor = results.get(outNames.indexOf("pair")) as OnnxTensor
        val stAll = stateTensor.value as Array<FloatArray>
        val dgAll = digitTensor.value as Array<FloatArray>
        val prAll = pairTensor.value as Array<FloatArray>
        val tState = temperature["state"] ?: 1.0
        val tDigit = temperature["digit"] ?: 1.0
        val tPair = temperature["pair"] ?: 1.0
        val out = ArrayList<SlotPred>(batch)
        for (b in 0 until batch) {
            val sp = softmax(DoubleArray(3) { stAll[b][it].toDouble() }, tState)
            val dp = softmax(DoubleArray(10) { dgAll[b][it].toDouble() }, tDigit)
            val pp = softmax(DoubleArray(10) { prAll[b][it].toDouble() }, tPair)
            val sK = argmax(sp)
            val dK = argmax(dp)
            val pK = argmax(pp)
            out.add(
                SlotPred(
                    state = STATES[sK], stateIdx = sK, stateConf = sp[sK], stateProbs = sp,
                    digit = dK, digitConf = dp[dK], digitProbs = dp,
                    pair = pK, pairConf = pp[pK], pairProbs = pp,
                    alignedDigitConf = sp[0] * dp[dK],
                    transitionPairConf = sp[1] * pp[pK],
                )
            )
        }
        results.close()
        tensor.close()
        return out
    }

    private fun argmax(a: DoubleArray): Int {
        var k = 0
        for (i in 1 until a.size) if (a[i] > a[k]) k = i
        return k
    }
}

// ---------------------------------------------------------------- rec (CTC)
class RecOcr(
    modelPath: String,
    private val ort: OrtSupport,
    characterList: List<String>,
    intraThreads: Int = 0,
) {
    private val session: OrtSession
    private val inputName: String
    // index 0 = blank, 1..N = model chars, N+1 = space (mirrors CTCLabelDecode)
    private val characters: List<String> = listOf("blank") + characterList + listOf(" ")

    init {
        val so = ort.sessionOptions(intraThreads, 0)
        session = ort.env.createSession(modelPath, so)
        so.close()
        inputName = session.inputNames.first()
    }

    fun close() {
        session.close()
    }

    fun recognize(cropIn: Mat): Pair<String, Double> {
        val img = ImageOps.bgr3(cropIn)
        val h = img.rows()
        val w = img.cols()
        if (h < 2 || w < 2) return Pair("", 0.0)
        val imgH = 48
        val ratio = w.toDouble() / h.toDouble()
        val maxWh = maxOf(320.0 / 48.0, ratio)
        val imgW = (imgH * maxWh).toInt()
        val resizedW = if (ceil(imgH * ratio) > imgW) imgW else ceil(imgH * ratio).toInt()
        val rw = maxOf(1, resizedW)
        val resized = Mat()
        Imgproc.resize(img, resized, Size(rw.toDouble(), imgH.toDouble()))
        val bytes = ByteArray(imgH * rw * 3)
        resized.get(0, 0, bytes)
        resized.release()
        val data = FloatArray(3 * imgH * imgW)
        val n = imgH * imgW
        val scale = 2.0f / 255.0f
        for (y in 0 until imgH) {
            for (x in 0 until rw) {
                val o = (y * rw + x) * 3
                val dst = y * imgW + x
                data[dst] = ((bytes[o].toInt() and 0xFF) * scale - 1.0f)
                data[n + dst] = ((bytes[o + 1].toInt() and 0xFF) * scale - 1.0f)
                data[2 * n + dst] = ((bytes[o + 2].toInt() and 0xFF) * scale - 1.0f)
            }
        }
        val tensor = ort.floatTensor(data, longArrayOf(1, 3, imgH.toLong(), imgW.toLong()))
        val results = session.run(mapOf(inputName to tensor))
        val outTensor = results.get(0) as OnnxTensor
        val raw = outTensor.value as Array<Array<FloatArray>> // [1][T][C]
        val decoded = ctcDecode(raw[0])
        results.close()
        tensor.close()
        return decoded
    }

    private fun ctcDecode(preds: Array<FloatArray>): Pair<String, Double> {
        val sb = StringBuilder()
        val confs = ArrayList<Double>()
        var prev = -1
        for (t in preds.indices) {
            val row = preds[t]
            var best = 0
            var bestP = row[0]
            for (c in 1 until row.size) {
                if (row[c] > bestP) {
                    bestP = row[c]
                    best = c
                }
            }
            if (best != prev && best != 0) {
                val ch = if (best < characters.size) characters[best] else ""
                sb.append(ch)
                confs.add(PyMath.round(bestP.toDouble(), 5))
            }
            prev = best
        }
        if (confs.isEmpty()) return Pair(sb.toString(), 0.0)
        var sum = 0.0
        for (c in confs) sum += c
        return Pair(sb.toString(), PyMath.round(sum / confs.size, 5))
    }
}
