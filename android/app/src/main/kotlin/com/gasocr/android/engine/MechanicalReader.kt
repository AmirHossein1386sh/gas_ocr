package com.gasocr.android.engine

import org.json.JSONArray
import org.json.JSONObject
import org.opencv.core.Core
import org.opencv.core.CvType
import org.opencv.core.Mat
import org.opencv.core.Rect
import org.opencv.core.Scalar
import org.opencv.imgproc.Imgproc
import kotlin.math.abs

data class MechanicalOutcome(
    val digits: String,
    val allValid: Boolean,
    val resolvedAll: Boolean,
    val validCount: Int,
    val meanConf: Double,
    val minConf: Double,
    val score: Double,
    val wheels: JSONArray,
    val grid: DoubleArray,
    val variantsUsed: List<String>,
    val accepted: Boolean,
    val lastWheelEstimated: Boolean,
    val carryOk: Boolean,
    val split: Boolean,
    val transitionSlots: Int,
    val usedCnn: Boolean,
    val coarseTop: JSONArray,
) {
    fun toJson(): JSONObject {
        val o = JSONObject()
        o.put("digits", digits)
        o.put("all_valid", allValid)
        o.put("resolved_all", resolvedAll)
        o.put("valid_count", validCount)
        o.put("mean_conf", PyMath.round(meanConf, 4))
        o.put("min_conf", PyMath.round(minConf, 4))
        o.put("score", PyMath.round(score, 4))
        o.put("wheels", wheels)
        o.put("grid", JSONArray(listOf(grid[0], grid[1])))
        o.put("variants_used", JSONArray(variantsUsed))
        o.put("accepted", accepted)
        o.put("method", "mechanical_slots")
        o.put("last_wheel_estimated", lastWheelEstimated)
        o.put("carry_ok", carryOk)
        o.put("split", split)
        o.put("transition_slots", transitionSlots)
        o.put("used_cnn", usedCnn)
        o.put("coarse_top", coarseTop)
        return o
    }
}

/** Port of PaddleOcrOnnx.read_mechanical_display (slot-CNN production path). */
class MechanicalReader(private val cfg: EngineConfig, private val slotCnn: SlotCnn, private val rec: RecOcr) {
    private data class PhaseProbe(val dx: Double, val dy: Double, val joint: Double, val pred: SlotPred)

    private data class GridResult(val json: JSONObject, val accepted: Boolean, val resolvedAll: Boolean, val validCount: Int, val score: Double)

    private data class CropBox(val x1: Int, val y1: Int, val x2: Int, val y2: Int)

    private data class WheelComp(
        val x: Int, val y: Int, val ww: Int, val hh: Int, val cx: Double, val cy: Double,
    )

    private data class ComponentProbe(
        val wheel: Int, val dx: Double, val wf: Double, val dy: Double, val hf: Double, val opIdx: Int,
    )

    companion object {
        /** A component-centred wheel digit is unresolved when a rival digit is within margin. */
        fun componentConflict(bestJoint: Double, secondJoint: Double, margin: Double): Boolean =
            secondJoint >= bestJoint - margin

        /** Keep a single digit from a wheel-slot recognition result. */
        fun digit1(textIn: String): Pair<String, Boolean> {
            val cleaned = StringBuilder()
            for (ch in textIn.trim()) {
                when {
                    ch.isDigit() -> cleaned.append(ch)
                    ch in "OoQDCc" -> cleaned.append('0')
                    ch in "Il|i]" -> cleaned.append('1')
                    ch in "Zz" -> cleaned.append('2')
                    ch in "Ss" -> cleaned.append('5')
                    ch == 'B' -> cleaned.append('8')
                    ch in "Gb" -> cleaned.append('6')
                    ch == 'T' -> cleaned.append('7')
                }
            }
            val s = cleaned.toString()
            if (s.length == 1) return Pair(s, true)
            return Pair("", false)
        }
    }

    private fun median(vals: List<Double>): Double {
        val s = vals.sorted()
        val m = s.size / 2
        return if (s.size % 2 == 1) s[m] else (s[m - 1] + s[m]) / 2.0
    }

    /**
     * Component-centred fallback for transparent-cover / tilted / non-standard
     * wheel rows where a fixed linear grid drifts off the rightmost red wheels.
     * Locates the eight vertical wheel blobs (dark ink or red background), takes
     * robust median wheel dimensions, then searches small shifts/scales around
     * each wheel centre with the same slot CNN. Only used when the calibrated
     * linear grid did not accept a reading.
     */
    private fun readComponentFallback(
        img: Mat,
        n: Int,
        coarseReport: JSONArray,
    ): GridResult? {
        val mech = "ocr.display.mechanical"
        val ccfg = "$mech.component_fallback"
        if (!cfg.b("$ccfg.enabled", true)) return null
        val h = img.rows()
        val w = img.cols()
        if (h < 16 || w < 32) return null

        val hsv = Mat()
        Imgproc.cvtColor(img, hsv, Imgproc.COLOR_BGR2HSV)
        val darkV = cfg.d("$ccfg.dark_v_below", 125.0)
        val redS = cfg.d("$ccfg.red_s_min", 55.0)
        val redHLow = cfg.d("$ccfg.red_h_low_below", 15.0)
        val redHHigh = cfg.d("$ccfg.red_h_high_above", 165.0)
        val dark = Mat()
        Core.inRange(hsv, Scalar(0.0, 0.0, 0.0), Scalar(179.0, 255.0, (darkV - 1.0).coerceAtLeast(0.0)), dark)
        val redA = Mat()
        val redB = Mat()
        val red = Mat()
        Core.inRange(hsv, Scalar(0.0, redS, 0.0), Scalar((redHLow - 1.0).coerceAtLeast(0.0), 255.0, 255.0), redA)
        Core.inRange(hsv, Scalar((redHHigh + 1.0).coerceAtMost(179.0), redS, 0.0), Scalar(179.0, 255.0, 255.0), redB)
        Core.bitwise_or(redA, redB, red)
        val mask = Mat()
        Core.bitwise_or(dark, red, mask)
        val kernel = Mat(3, 3, CvType.CV_8U, Scalar(1.0))
        val opened = Mat()
        Imgproc.morphologyEx(mask, opened, Imgproc.MORPH_OPEN, kernel)
        val labels = Mat()
        val stats = Mat()
        val centroids = Mat()
        val count = Imgproc.connectedComponentsWithStats(opened, labels, stats, centroids, 8, CvType.CV_32S)

        val comps = ArrayList<WheelComp>()
        val minArea = cfg.d("$ccfg.min_area_frac", 0.008) * h * w
        val minHFrac = cfg.d("$ccfg.min_height_frac", 0.25)
        val maxHFrac = cfg.d("$ccfg.max_height_frac", 0.95)
        val minWFrac = cfg.d("$ccfg.min_width_frac", 0.02)
        val maxWFrac = cfg.d("$ccfg.max_width_frac", 0.18)
        val minAspect = cfg.d("$ccfg.min_aspect", 1.0)
        val statsRow = IntArray(stats.cols())
        val centroidRow = DoubleArray(centroids.cols())
        for (i in 1 until count) {
            stats.get(i, 0, statsRow)
            val x = statsRow[0]; val y = statsRow[1]
            val ww = statsRow[2]; val hh = statsRow[3]
            val area = statsRow[4]
            if (area <= minArea) continue
            if (hh <= minHFrac * h || hh >= maxHFrac * h) continue
            if (ww <= minWFrac * w || ww >= maxWFrac * w) continue
            if (hh <= minAspect * ww) continue
            centroids.get(i, 0, centroidRow)
            comps.add(WheelComp(x, y, ww, hh, centroidRow[0], centroidRow[1]))
        }
        hsv.release(); dark.release(); redA.release(); redB.release(); red.release()
        mask.release(); kernel.release(); opened.release(); labels.release(); stats.release(); centroids.release()
        if (comps.size != n) return null
        comps.sortBy { it.x }

        val baseW = median(comps.map { it.ww.toDouble() })
        val baseH = median(comps.map { it.hh.toDouble() })
        if (baseW < 4.0 || baseH < 8.0) return null

        val dxFracs = cfg.dblList("$ccfg.dx_fracs") ?: listOf(0.0, 0.12, 0.24)
        val wfacs = cfg.dblList("$ccfg.width_fracs") ?: listOf(1.0, 1.3)
        val dyFracs = cfg.dblList("$ccfg.dy_fracs") ?: listOf(0.0)
        val hfacs = cfg.dblList("$ccfg.height_fracs") ?: listOf(1.0, 1.15)
        val opsNames = cfg.strList("$ccfg.ops")
            ?: listOf("clahe:2.0", "grayscale|clahe:2.0", "gamma:0.55|clahe:2.0")
        val opLists = opsNames.map { Preprocess.opsFromVariant(it) }

        val mats = ArrayList<Mat>()
        val meta = ArrayList<ComponentProbe>()
        for ((ci, comp) in comps.withIndex()) {
            for (dx in dxFracs) for (wf in wfacs) for (dy in dyFracs) for (hf in hfacs) {
                val cw = baseW * wf
                val ch = baseH * hf
                val ccx = comp.cx + dx * baseW
                val ccy = comp.cy + dy * baseH
                val x1 = maxOf(0, PyMath.roundInt(ccx - cw / 2.0))
                val x2 = minOf(w, PyMath.roundInt(ccx + cw / 2.0))
                val y1 = maxOf(0, PyMath.roundInt(ccy - ch / 2.0))
                val y2 = minOf(h, PyMath.roundInt(ccy + ch / 2.0))
                if (x2 - x1 < 3 || y2 - y1 < 4) continue
                val crop = img.submat(Rect(x1, y1, x2 - x1, y2 - y1)).clone()
                for ((oi, ops) in opLists.withIndex()) {
                    val proc = try {
                        Preprocess.applyOps(crop, ops)
                    } catch (_: Exception) {
                        continue
                    }
                    val bgr = ImageOps.bgr3(proc)
                    if (bgr !== proc) proc.release()
                    mats.add(bgr)
                    meta.add(ComponentProbe(ci, dx, wf, dy, hf, oi))
                }
                crop.release()
            }
        }
        if (mats.isEmpty()) return null
        val preds = slotCnn.classifyBatch(mats)
        mats.forEach { it.release() }
        if (preds.size != meta.size) return null

        fun argmaxD(a: DoubleArray): Int {
            var k = 0
            for (i in 1 until a.size) if (a[i] > a[k]) k = i
            return k
        }

        val probesPerWheel = meta.size / maxOf(1, comps.size)
        val bestIdx = IntArray(n) { -1 }
        val bestJoint = DoubleArray(n)
        val bestDigit = IntArray(n) { -1 }
        val bestByDigit = Array(n) { DoubleArray(10) }
        for (idx in preds.indices) {
            val p = preds[idx]
            if (p.stateIdx != 0) continue
            val wheel = meta[idx].wheel
            val d = argmaxD(p.digitProbs)
            val joint = p.stateProbs[0] * p.digitProbs[d]
            if (joint > bestByDigit[wheel][d]) bestByDigit[wheel][d] = joint
            if (joint > bestJoint[wheel]) {
                bestJoint[wheel] = joint
                bestDigit[wheel] = d
                bestIdx[wheel] = idx
            }
        }

        val alignStateMin = cfg.d("$mech.transition.align_state_min", 0.55)
        val alignDigitMin = cfg.d("$mech.transition.align_digit_min", 0.40)
        val conflictMargin = cfg.d("$ccfg.conflict_margin", 0.05)
        val wheels = ArrayList<JSONObject>()
        for (i in 0 until n) {
            val bi = bestIdx[i]
            if (bi < 0) {
                wheels.add(Mechanical.emptyWheel(i, "component_unreadable"))
                continue
            }
            val pred = preds[bi]
            val pm = meta[bi]
            val d = bestDigit[i]
            val joint = bestJoint[i]
            var second = 0.0
            for (k in 0 until 10) if (k != d && bestByDigit[i][k] > second) second = bestByDigit[i][k]
            val conflict = componentConflict(joint, second, conflictMargin)
            val stateConf = pred.stateProbs[0]
            val digitConf = pred.digitProbs[d]
            val ok = !conflict && stateConf >= alignStateMin && digitConf >= alignDigitMin && joint > 0.0
            val wheel = JSONObject()
            wheel.put("index", i)
            wheel.put("state", "aligned")
            wheel.put("digit", if (ok) d.toString() else "")
            wheel.put("resolved", if (ok) "aligned" else "unresolved")
            wheel.put("conf", if (ok) PyMath.round(joint, 4) else 0.0)
            wheel.put("state_conf", PyMath.round(stateConf, 4))
            wheel.put("digit_conf", PyMath.round(digitConf, 4))
            wheel.put("pair_conf", 0.0)
            wheel.put("lower", JSONObject.NULL)
            wheel.put("upper", JSONObject.NULL)
            wheel.put("pair", JSONObject.NULL)
            wheel.put("carry_ok", JSONObject.NULL)
            wheel.put("last_wheel_estimated", false)
            wheel.put("split", false)
            wheel.put("realigned", JSONArray(listOf(PyMath.round(pm.dx, 3), PyMath.round(pm.dy, 3))))
            wheel.put(
                "reason",
                when {
                    ok -> "component_aligned"
                    conflict -> "component_conflict"
                    else -> "component_low"
                },
            )
            wheel.put("probes", probesPerWheel)
            wheel.put("state_probs", JSONArray(pred.stateProbs.map { PyMath.round(it, 4) }))
            wheel.put("ocr_digit", "")
            wheel.put("ocr_conf", 0.0)
            wheel.put("ocr_verified", "none")
            wheels.add(wheel)
        }
        Mechanical.applyCarryConstraint(wheels, n)
        val acceptMean = cfg.d("$mech.accept_mean_conf", 0.83)
        val acceptMin = cfg.d("$mech.accept_min_conf", 0.55)
        val acc = Mechanical.computeDisplayAcceptance(wheels, n, acceptMean, acceptMin, cfg)
        val publicWheels = JSONArray()
        for (wheel in wheels) publicWheels.put(Mechanical.wheelPublic(wheel))
        val centers = comps.map { it.cx }.sorted()
        val diffs = (1 until centers.size).map { centers[it] - centers[it - 1] }.sorted()
        val pitch = median(diffs)
        val xStart = if (w > 0) (comps[0].cx - pitch / 2.0) / w else 0.0
        val span = if (w > 0) pitch * n / w else 0.0
        val json = JSONObject()
        json.put("digits", acc.digits)
        json.put("all_valid", acc.resolvedAll)
        json.put("resolved_all", acc.resolvedAll)
        json.put("valid_count", acc.validCount)
        json.put("mean_conf", PyMath.round(acc.meanConf, 4))
        json.put("min_conf", PyMath.round(acc.minConf, 4))
        json.put("score", PyMath.round(acc.score, 4))
        json.put("wheels", publicWheels)
        json.put("grid", JSONArray(listOf(PyMath.round(xStart, 4), PyMath.round(span, 4))))
        json.put("variants_used", JSONArray(opsNames))
        json.put("accepted", acc.accepted)
        json.put("method", "mechanical_slots")
        json.put("last_wheel_estimated", acc.lastWheelEstimated)
        json.put("carry_ok", acc.carryOk)
        json.put("split", acc.split)
        json.put("transition_slots", acc.transitionSlots)
        json.put("used_cnn", true)
        json.put("coarse_top", coarseReport)
        json.put("component_fallback", true)
        return GridResult(json, acc.accepted, acc.resolvedAll, acc.validCount, acc.score)
    }

    fun read(tightCrop: Mat, ocrCfg: EngineConfig = cfg): MechanicalOutcome {
        val mech = "ocr.display.mechanical"
        val n = cfg.i("$mech.slots", 8)
        val y0f = cfg.d("$mech.y_start", 0.14)
        val y1f = cfg.d("$mech.y_end", 0.86)
        val widthFrac = cfg.d("$mech.slot_width_frac", 0.92)
        val pad = cfg.i("$mech.border_pad", 8)
        val xStarts = cfg.dblList("$mech.x_starts") ?: listOf(0.05, 0.065, 0.08, 0.095)
        val spans = cfg.dblList("$mech.spans") ?: listOf(0.84, 0.88, 0.92)
        val variants = cfg.strList("$mech.slot_variants") ?: listOf("clahe:2.0", "gamma:0.55", "gamma:0.55|clahe:2.0", "clahe:3.0")
        val fixedVariants = cfg.strList("$mech.fixed_variants") ?: emptyList()
        val skipConf = cfg.d("$mech.skip_variant_if_conf", 0.88)
        val acceptMean = cfg.d("$mech.accept_mean_conf", 0.83)
        val acceptMin = cfg.d("$mech.accept_min_conf", 0.55)
        val cnnTopK = maxOf(1, cfg.i("$mech.cnn_top_k", 2))

        val tcfg = "$mech.transition"
        val alignFastState = cfg.d("$tcfg.align_fast_state", 0.80)
        val alignFastDigit = cfg.d("$tcfg.align_fast_digit", 0.70)
        val alignStateMin = cfg.d("$tcfg.align_state_min", 0.55)
        val alignDigitMin = cfg.d("$tcfg.align_digit_min", 0.40)
        val transStateMin = cfg.d("$tcfg.trans_state_min", 0.55)
        val pairMin = cfg.d("$tcfg.pair_min", 0.60)
        val unreadableStateMin = cfg.d("$tcfg.unreadable_state_min", 0.55)
        val splitShare = cfg.d("$tcfg.split_share_min", 0.25)
        val splitProbeConf = cfg.d("$tcfg.split_probe_conf", 0.65)
        val splitVoteShare = cfg.d("$tcfg.split_vote_share_min", 0.20)
        val carryCheck = cfg.b("$tcfg.carry_check", true)
        val lastUnreadableAsZero = cfg.b("$tcfg.last_unreadable_as_zero", true)
        val ocrVetoConf = cfg.d("$tcfg.ocr_veto_conf", 0.90)
        val ocrPenalty = cfg.d("$tcfg.ocr_disagree_penalty", 0.75)
        val ocrVerifyVariants = cfg.b("$tcfg.ocr_verify_variants", true)

        val pcfg = "$mech.phase_search"
        val phaseEnabled = cfg.b("$pcfg.enabled", true)
        val dxFracs = cfg.dblList("$pcfg.dx_fracs") ?: listOf(-0.12, 0.0, 0.12)
        val dyFracs = cfg.dblList("$pcfg.dy_fracs") ?: listOf(-0.08, 0.0, 0.08)
        val alignRecState = cfg.d("$pcfg.align_recover_state", 0.70)
        val alignRecDigit = cfg.d("$pcfg.align_recover_digit", 0.65)
        val alignRecJoint = cfg.d("$pcfg.align_recover_joint", 0.50)
        val conflictMargin = cfg.d("$pcfg.digit_conflict_margin", 0.05)

        val img = ImageOps.bgr3(tightCrop)
        val h = img.rows()
        val w = img.cols()
        val y0 = maxOf(0, PyMath.roundInt(y0f * h))
        val y1 = minOf(h, PyMath.roundInt(y1f * h))
        if (y1 - y0 < 4 || w < 16) {
            val wheels = JSONArray()
            for (i in 0 until n) wheels.put(Mechanical.emptyWheel(i, "tiny_crop"))
            return MechanicalOutcome(
                "?".repeat(n), false, false, 0, 0.0, 0.0, 0.0, wheels,
                doubleArrayOf(xStarts[0], spans[0]), emptyList(), false, false, false, false, 0, false, JSONArray(),
            )
        }
        val slotH = (y1 - y0).toDouble()

        fun cropRaw(xStart: Double, span: Double, i: Int, dxFrac: Double = 0.0, dyFrac: Double = 0.0): Mat? {
            val pitch = span / n.toDouble()
            val sw = pitch * widthFrac
            val cx = xStart + pitch * (i + 0.5)
            val sx1 = (cx - sw / 2.0) * w + dxFrac * sw * w
            val sx2 = (cx + sw / 2.0) * w + dxFrac * sw * w
            val yy0 = y0 + dyFrac * slotH
            val yy1 = y1 + dyFrac * slotH
            val X1 = maxOf(0, PyMath.roundInt(sx1))
            val X2 = minOf(w, PyMath.roundInt(sx2))
            val Y1 = maxOf(0, PyMath.roundInt(yy0))
            val Y2 = minOf(h, PyMath.roundInt(yy1))
            if (X2 - X1 < 3 || Y2 - Y1 < 4) return null
            return img.submat(Rect(X1, Y1, X2 - X1, Y2 - Y1)).clone()
        }

        fun cropPadded(xStart: Double, span: Double, i: Int): Mat? {
            val c = cropRaw(xStart, span, i) ?: return null
            if (pad > 0) {
                val out = Mat()
                Core.copyMakeBorder(c, out, 0, 0, pad, pad, Core.BORDER_REPLICATE, Scalar(0.0, 0.0, 0.0))
                c.release()
                return out
            }
            return c
        }

        // ---- stage 1: coarse grid search with the slot CNN
        val grids = ArrayList<Pair<Double, Double>>()
        for (sp in spans) for (xs in xStarts) grids.add(Pair(xs, sp))
        val flat = ArrayList<Mat>()
        val layout = ArrayList<IntArray>()
        for ((xs, sp) in grids) {
            val row = IntArray(n) { -1 }
            for (i in 0 until n) {
                val c = cropRaw(xs, sp, i)
                if (c != null) {
                    row[i] = flat.size
                    flat.add(c)
                }
            }
            layout.add(row)
        }
        val preds = slotCnn.classifyBatch(flat)
        data class Coarse(val xs: Double, val sp: Double, val score: Double, val meanConf: Double, val minConf: Double, val digits: String)
        val cnnCoarse = ArrayList<Coarse>()
        for (gi in grids.indices) {
            val (xs, sp) = grids[gi]
            val qs = ArrayList<Double>()
            val digitsC = StringBuilder()
            for (i in 0 until n) {
                val idx = layout[gi][i]
                if (idx < 0 || idx >= preds.size) {
                    qs.add(0.0); digitsC.append('?'); continue
                }
                val p = preds[idx]
                val q = maxOf(p.alignedDigitConf, 0.85 * p.transitionPairConf)
                qs.add(q)
                when (p.state) {
                    "aligned" -> digitsC.append(p.digit)
                    "transition" -> digitsC.append(p.pairStr.lowercase())
                    "unreadable" -> digitsC.append('?')
                    else -> digitsC.append('U')
                }
            }
            val meanQ = qs.average()
            val minQ = qs.min()
            cnnCoarse.add(Coarse(xs, sp, meanQ + 0.5 * minQ, meanQ, minQ, digitsC.toString()))
        }
        cnnCoarse.sortWith(compareByDescending { it.score })
        val coarseReport = JSONArray()
        for (c in cnnCoarse.take(maxOf(cnnTopK, 3))) {
            coarseReport.put(
                JSONObject()
                    .put("grid", JSONArray(listOf(c.xs, c.sp)))
                    .put("digits", c.digits)
                    .put("mean", PyMath.round(c.meanConf, 4))
                    .put("min", PyMath.round(c.minConf, 4))
                    .put("score", PyMath.round(c.score, 4)),
            )
        }
        flat.forEach { it.release() }

        fun classifyProbes(crops: List<Mat?>): List<SlotPred?> {
            val idxs = crops.indices.filter { crops[it] != null }
            val out = ArrayList<SlotPred?>(crops.size)
            for (k in crops.indices) out.add(null)
            if (idxs.isEmpty()) return out
            val got = slotCnn.classifyBatch(idxs.map { crops[it]!! })
            for (pos in idxs.indices) out[idxs[pos]] = got[pos]
            return out
        }

        fun ocrVerifier(slotPadded: Mat?): Triple<Boolean, String, Double> {
            if (slotPadded == null) return Triple(false, "", 0.0)
            val (text, conf) = rec.recognize(slotPadded)
            val (digit, exact) = digit1(text)
            return Triple(exact && text.trim().isNotEmpty(), if (exact) digit else "", conf)
        }

        fun argmaxD(a: DoubleArray): Int {
            var k = 0
            for (i in 1 until a.size) if (a[i] > a[k]) k = i
            return k
        }

        fun applyOcrVerifier(wheel: JSONObject, votes: List<Pair<String, Double>>) {
            val valid = votes.filter { it.first.isNotEmpty() }
            if (valid.isEmpty()) {
                wheel.put("ocr_digit", "")
                wheel.put("ocr_conf", 0.0)
                wheel.put("ocr_verified", "none")
                return
            }
            var bestD = ""
            var bestC = -1.0
            for ((d, c) in valid) if (c > bestC) { bestC = c; bestD = d }
            wheel.put("ocr_digit", bestD)
            wheel.put("ocr_conf", PyMath.round(bestC, 4))
            val res = wheel.optString("resolved")
            val agree: Boolean? = when (res) {
                "aligned" -> valid.any { it.first == wheel.optString("digit") }
                // Mirror the Python oracle exactly: string digit vs integer lower/upper never matches.
                "lower" -> {
                    val lower = wheel.opt("lower")
                    val upper = wheel.opt("upper")
                    valid.any { it.first == lower || it.first == upper }
                }
                "estimated_zero" -> valid.any { it.first == "0" }
                else -> null
            }
            if (agree == null) {
                wheel.put("ocr_verified", "none")
                return
            }
            if (agree) {
                wheel.put("ocr_verified", "agree")
            } else {
                wheel.put("ocr_verified", "disagree")
                if (bestC >= ocrVetoConf && res in listOf("aligned", "lower", "estimated_zero")) {
                    wheel.put("conf", PyMath.round(((wheel.opt("conf") as Number).toDouble()) * ocrPenalty, 4))
                }
            }
        }

        fun readGrid(xStart: Double, span: Double): GridResult {
            val rawCrops = (0 until n).map { cropRaw(xStart, span, it) }
            val rawPreds = classifyProbes(rawCrops)
            val usedVariants = sortedSetOf<String>()
            val wheels = ArrayList<JSONObject>()
            for (i in 0 until n) {
                val rp = rawPreds[i]
                if (rp == null) {
                    wheels.add(Mechanical.emptyWheel(i, "no_crop"))
                    continue
                }
                val padded = cropPadded(xStart, span, i)
                val (okRaw, dRaw, cRaw) = ocrVerifier(padded)
                val ocrVotes = ArrayList<Pair<String, Double>>()
                ocrVotes.add(Pair(if (okRaw) dRaw else "", if (okRaw) cRaw else 0.0))

                val rawBestDigit = argmaxD(rp.digitProbs)
                val rawAlignedConf = rp.stateProbs[0] * rp.digitProbs[rawBestDigit]
                val fastAligned = rp.stateIdx == 0 && rp.stateProbs[0] >= alignFastState &&
                    rp.digitProbs[rawBestDigit] >= alignFastDigit && rawAlignedConf >= skipConf
                if (fastAligned) {
                    val wheel = JSONObject()
                    wheel.put("index", i)
                    wheel.put("state", "aligned")
                    wheel.put("digit", rawBestDigit.toString())
                    wheel.put("resolved", "aligned")
                    wheel.put("conf", PyMath.round(rawAlignedConf, 4))
                    wheel.put("state_conf", PyMath.round(rp.stateProbs[0], 4))
                    wheel.put("digit_conf", PyMath.round(rp.digitProbs[rawBestDigit], 4))
                    wheel.put("pair_conf", 0.0)
                    wheel.put("lower", JSONObject.NULL)
                    wheel.put("upper", JSONObject.NULL)
                    wheel.put("pair", JSONObject.NULL)
                    wheel.put("carry_ok", JSONObject.NULL)
                    wheel.put("last_wheel_estimated", false)
                    wheel.put("split", false)
                    wheel.put("realigned", JSONObject.NULL)
                    wheel.put("reason", "fast_aligned")
                    wheel.put("probes", 1)
                    wheel.put("state_probs", JSONArray(rp.stateProbs.map { PyMath.round(it, 4) }))
                    applyOcrVerifier(wheel, ocrVotes)
                    wheels.add(wheel)
                    @Suppress("UNUSED_EXPRESSION") padded
                    continue
                }

                val probes = ArrayList<Pair<Double, SlotPred>>()
                probes.add(Pair(1.0, rp))
                val probeCrops = ArrayList<Mat>()
                val probeOps = ArrayList<List<String>>()
                for (variant in variants) {
                    val ops = Preprocess.opsFromVariant(variant)
                    if (ops.isEmpty() || rawCrops[i] == null) continue
                    val proc: Mat = try {
                        Preprocess.applyOps(rawCrops[i]!!, ops)
                    } catch (_: Exception) {
                        continue
                    }
                    val proc3 = ImageOps.bgr3(proc)
                    probeCrops.add(proc3)
                    probeOps.add(ops)
                    usedVariants.add(variant)
                }
                if (probeCrops.isNotEmpty()) {
                    val vpreds = slotCnn.classifyBatch(probeCrops)
                    for (k in probeOps.indices) {
                        probes.add(Pair(1.0, vpreds[k]))
                        if (ocrVerifyVariants && padded != null) {
                            try {
                                val pcrop = Preprocess.applyOps(padded, probeOps[k])
                                val (okV, dV, cV) = ocrVerifier(ImageOps.bgr3(pcrop))
                                if (okV) ocrVotes.add(Pair(dV, cV))
                            } catch (_: Exception) {
                            }
                        }
                    }
                }

                val phaseProbes = ArrayList<PhaseProbe>()
                if (phaseEnabled) {
                    val combos = ArrayList<Pair<Double, Double>>()
                    for (dx in dxFracs) for (dy in dyFracs) {
                        if (!(abs(dx) < 1e-9 && abs(dy) < 1e-9)) combos.add(Pair(dx, dy))
                    }
                    val pCrops = combos.map { cropRaw(xStart, span, i, it.first, it.second) }
                    val ppreds = classifyProbes(pCrops)
                    for (k in combos.indices) {
                        val pp = ppreds[k] ?: continue
                        val pd = argmaxD(pp.digitProbs)
                        val joint = pp.stateProbs[0] * pp.digitProbs[pd]
                        phaseProbes.add(PhaseProbe(combos[k].first, combos[k].second, joint, pp))
                    }
                }

                fun resolveFromProbe(pred: SlotPred, realigned: List<Double>?, reason: String): JSONObject {
                    val pd = argmaxD(pred.digitProbs)
                    val joint = pred.stateProbs[0] * pred.digitProbs[pd]
                    val wheel = JSONObject()
                    wheel.put("index", i)
                    wheel.put("state", "aligned")
                    wheel.put("digit", pd.toString())
                    wheel.put("resolved", "aligned")
                    wheel.put("conf", PyMath.round(joint, 4))
                    wheel.put("state_conf", PyMath.round(pred.stateProbs[0], 4))
                    wheel.put("digit_conf", PyMath.round(pred.digitProbs[pd], 4))
                    wheel.put("pair_conf", 0.0)
                    wheel.put("lower", JSONObject.NULL)
                    wheel.put("upper", JSONObject.NULL)
                    wheel.put("pair", JSONObject.NULL)
                    wheel.put("carry_ok", JSONObject.NULL)
                    wheel.put("last_wheel_estimated", false)
                    wheel.put("split", false)
                    wheel.put(
                        "realigned",
                        if (realigned == null) JSONObject.NULL else JSONArray(realigned),
                    )
                    wheel.put("reason", reason)
                    wheel.put("probes", probes.size + phaseProbes.size)
                    wheel.put("state_probs", JSONArray(pred.stateProbs.map { PyMath.round(it, 4) }))
                    applyOcrVerifier(wheel, ocrVotes)
                    return wheel
                }

                // Recovery candidates: phase probes with a confident aligned digit.
                val recList = ArrayList<PhaseProbe>()
                for (pp in phaseProbes) {
                    val pd = argmaxD(pp.pred.digitProbs)
                    if (pp.pred.stateIdx == 0 && pp.pred.stateProbs[0] >= alignRecState &&
                        pp.pred.digitProbs[pd] >= alignRecDigit && pp.joint >= alignRecJoint
                    ) {
                        recList.add(pp)
                    }
                }
                if (recList.isNotEmpty()) {
                    recList.sortWith(compareByDescending { it.joint })
                    val best = recList[0]
                    val bdigit = argmaxD(best.pred.digitProbs)
                    val conflict = recList.drop(1).any {
                        argmaxD(it.pred.digitProbs) != bdigit && it.joint >= best.joint - conflictMargin
                    }
                    if (!conflict) {
                        wheels.add(
                            resolveFromProbe(
                                best.pred, listOf(PyMath.round(best.dx, 3), PyMath.round(best.dy, 3)), "phase_recovered",
                            ),
                        )
                        continue
                    }
                }

                val agg = Mechanical.aggregateProbeDistributions(probes, cfg)
                val wheel = Mechanical.decideWheel(i, agg, n, cfg, probes.size + phaseProbes.size)
                applyOcrVerifier(wheel, ocrVotes)
                wheels.add(wheel)
            }

            if (carryCheck) Mechanical.applyCarryConstraint(wheels, n)
            val acc = Mechanical.computeDisplayAcceptance(wheels, n, acceptMean, acceptMin, cfg)
            val publicWheels = JSONArray()
            for (wheel in wheels) publicWheels.put(Mechanical.wheelPublic(wheel))
            val json = JSONObject()
            json.put("digits", acc.digits)
            json.put("all_valid", acc.resolvedAll)
            json.put("resolved_all", acc.resolvedAll)
            json.put("valid_count", acc.validCount)
            json.put("mean_conf", PyMath.round(acc.meanConf, 4))
            json.put("min_conf", PyMath.round(acc.minConf, 4))
            json.put("score", PyMath.round(acc.score, 4))
            json.put("wheels", publicWheels)
            json.put("grid", JSONArray(listOf(xStart, span)))
            json.put("variants_used", JSONArray(usedVariants.toList()))
            json.put("accepted", acc.accepted)
            json.put("method", "mechanical_slots")
            json.put("last_wheel_estimated", acc.lastWheelEstimated)
            json.put("carry_ok", acc.carryOk)
            json.put("split", acc.split)
            json.put("transition_slots", acc.transitionSlots)
            json.put("used_cnn", true)
            return GridResult(json, acc.accepted, acc.resolvedAll, acc.validCount, acc.score)
        }

        val gridResults = cnnCoarse.take(cnnTopK).map {
            val g = readGrid(it.xs, it.sp)
            g.json.put("coarse_top", coarseReport)
            g
        }
        val sorted = gridResults.sortedWith(
            compareByDescending<GridResult> { it.accepted }
                .thenByDescending { it.resolvedAll }
                .thenByDescending { it.validCount }
                .thenByDescending { it.score },
        )
        var chosen = sorted[0]
        if (!chosen.accepted && cfg.b("$mech.component_fallback.enabled", true)) {
            val fb = readComponentFallback(img, n, coarseReport)
            if (fb != null && fb.accepted) chosen = fb
        }
        val g = chosen.json
        return MechanicalOutcome(
            digits = g.getString("digits"),
            allValid = g.getBoolean("all_valid"),
            resolvedAll = g.getBoolean("resolved_all"),
            validCount = g.getInt("valid_count"),
            meanConf = g.getDouble("mean_conf"),
            minConf = g.getDouble("min_conf"),
            score = g.getDouble("score"),
            wheels = g.getJSONArray("wheels"),
            grid = doubleArrayOf(xStartOf(g), spanOf(g)),
            variantsUsed = (0 until g.getJSONArray("variants_used").length()).map { g.getJSONArray("variants_used").getString(it) },
            accepted = g.getBoolean("accepted"),
            lastWheelEstimated = g.getBoolean("last_wheel_estimated"),
            carryOk = g.getBoolean("carry_ok"),
            split = g.getBoolean("split"),
            transitionSlots = g.getInt("transition_slots"),
            usedCnn = g.getBoolean("used_cnn"),
            coarseTop = g.getJSONArray("coarse_top"),
        )
    }

    private fun xStartOf(g: JSONObject): Double = g.getJSONArray("grid").getDouble(0)
    private fun spanOf(g: JSONObject): Double = g.getJSONArray("grid").getDouble(1)
}
