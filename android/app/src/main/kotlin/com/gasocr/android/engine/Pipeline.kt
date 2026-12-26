package com.gasocr.android.engine

import org.json.JSONArray
import org.json.JSONObject
import org.opencv.core.Core
import org.opencv.core.CvType
import org.opencv.core.Mat
import org.opencv.core.Rect
import org.opencv.core.Scalar
import org.opencv.core.Size
import org.opencv.imgproc.Imgproc
import java.security.MessageDigest
import java.util.Locale
import kotlin.math.exp
import kotlin.math.ln
import kotlin.math.max
import kotlin.math.min

/** Port of pipeline.py (4-model native engine). */
class Pipeline(
    private val cfg: EngineConfig,
    private val configJson: String,
    private val detector: Detector,
    private val orientation: OrientationClassifier,
    private val slotCnn: SlotCnn,
    private val rec: RecOcr,
) {
    private val configHash: String by lazy {
        val md = MessageDigest.getInstance("SHA-256")
        md.digest(configJson.toByteArray(Charsets.UTF_8)).joinToString("") { "%02x".format(it) }.substring(0, 12)
    }
    private val mechReader = MechanicalReader(cfg, slotCnn, rec)

    data class AnalyzeOutput(val result: JSONObject, val upright: Mat)

    /** Run every ONNX session once on synthetic data so startup cost is paid before "ready". */
    fun warmup() {
        val dummy = Mat(240, 320, CvType.CV_8UC3, Scalar(128.0, 128.0, 128.0))
        val slot = Mat(SlotCnn.CROP_H, SlotCnn.CROP_W, CvType.CV_8UC3, Scalar(100.0, 100.0, 100.0))
        val line = Mat(48, 160, CvType.CV_8UC3, Scalar(100.0, 100.0, 100.0))
        try {
            detector.detect(dummy)
            orientation.classifyBgr(dummy)
            slotCnn.classifyBatch(listOf(slot))
            rec.recognize(line)
        } finally {
            dummy.release(); slot.release(); line.release()
        }
    }

    fun analyze(imgIn: Mat, source: String = "bytes"): JSONObject {
        val img = ImageOps.bgr3(imgIn)
        val tStart = System.nanoTime()
        val raw = cfg
        val timings = JSONObject()
        val warnings = JSONArray()
        val inputH = img.rows()
        val inputW = img.cols()

        // 1) orientation (EXIF already applied by decode) + rare evidence fusion
        var t0 = System.nanoTime()
        val (oriInfo, k) = resolveOrientation(img)
        val imgUp = ImageOps.rotateCorrect(img, k)
        timings.put("orientation", msSince(t0))
        val oriMin = cfg.d("orientation.min_conf", 0.60)
        val oriMethod = oriInfo.optString("method", "")
        if (oriMethod == "ocr_fallback") warnings.put("orientation_ocr_fallback")
        else if (oriInfo.optDouble("confidence", 0.0) < oriMin) warnings.put("orientation_low_confidence")

        // 2) OpenCV quality analysis on the upright image
        t0 = System.nanoTime()
        val quality = Quality.analyzeQuality(imgUp, cfg)
        timings.put("quality", msSince(t0))

        // 3) detection: raw first, adaptive rescue only when needed
        t0 = System.nanoTime()
        val detRes = detectWithRescue(imgUp, quality, null)
        timings.put("detect", msSince(t0))
        val detByName = LinkedHashMap<String, Detection>()
        for (d in detRes.dets) detByName[d.name] = d

        // 4) display window
        t0 = System.nanoTime()
        var dispOut = readDisplay(imgUp, detByName["display"])

        // 4b) display zoom rescue: only when raw detection missed the display
        // entirely, and only keep the rescued box if OCR accepts a full reading.
        // Otherwise a spurious low-quality box turns a clean retry into a noisy
        // review without improving recognition.
        var zoomSerialDets: List<Detection> = emptyList()
        var zoomWasRun = false
        var detectZoomMs = 0.0
        if (cfg.b("detector.zoom_rescue", true) && detByName["display"] == null) {
            val tz = System.nanoTime()
            val zoom = detectZoomCandidates(imgUp, includeCenter = true)
            zoomWasRun = true
            zoomSerialDets = zoom.first.filter { it.name == "serial" }
            val zdDisp = zoom.first.filter { it.name == "display" }.maxByOrNull { it.conf }
            if (zdDisp != null) {
                val candDisp = readDisplay(imgUp, zdDisp)
                if (candDisp.optString("status") == "ok") {
                    detByName["display"] = zdDisp
                    dispOut = candDisp
                    warnings.put("display_zoom_rescue")
                }
            }
            detectZoomMs += msSince(tz)
        }
        timings.put("ocr_display", msSince(t0))

        // 5) printed serial line; fall back to low-threshold zoomed views only
        // when the primary path did not accept a serial. Rescue boxes need strong
        // geometry/length/OCR evidence and never replace an accepted primary read.
        t0 = System.nanoTime()
        var serOut = readSerial(imgUp, detByName["serial"], emptyList(), detByName)
        if (serOut.optString("status") != "ok" && cfg.b("detector.zoom_rescue", true)) {
            if (!zoomWasRun) {
                val tz = System.nanoTime()
                val zoom = detectZoomCandidates(imgUp, includeCenter = false)
                zoomSerialDets = zoom.first.filter { it.name == "serial" }
                detectZoomMs += msSince(tz)
            }
            if (zoomSerialDets.isNotEmpty()) {
                val rescued = readSerial(imgUp, detByName["serial"], zoomSerialDets, detByName)
                if (rescued.optString("status") == "ok") {
                    if (rescued.optBoolean("_zoom_rescue_used", false)) warnings.put("serial_zoom_rescue")
                    rescued.remove("_zoom_rescue_used")
                    serOut = rescued
                }
            }
        }
        serOut.remove("_zoom_rescue_used")
        timings.put("ocr_serial", msSince(t0))
        if (detectZoomMs > 0.0) timings.put("detect_zoom", round1(detectZoomMs))

        timings.put("total", round1((System.nanoTime() - tStart) / 1_000_000.0))

        // 6) status + confidence band + warnings
        val dispDet = detByName.containsKey("display")
        val serDet = detByName.containsKey("serial")
        var dispOk = dispOut.optString("status") == "ok"
        var serOk = serOut.optString("status") == "ok"
        val oriAmbiguous = oriInfo.optBoolean("ambiguous", false)
        val oriConf = oriInfo.optDouble("confidence", 0.0)
        val displayConf = when {
            !dispDet -> 0.0
            dispOk -> dispOut.optDouble("effective_conf", 0.0)
            else -> dispOut.optDouble("ocr_conf", 0.0)
        }
        val inferenceConf = max(0.0, min(oriConf, displayConf))
        val retryBelow = cfg.d("confidence.retry_below", 0.40)

        if (dispOut.optBoolean("last_wheel_estimated", false)) warnings.put("last_wheel_estimated")
        if (oriAmbiguous) warnings.put("orientation_ambiguous")
        if (inferenceConf < retryBelow) warnings.put("inference_low_confidence")

        var messageCode = ""
        val status: String
        if (!dispDet || dispOut.optString("status") == "missing") {
            status = "needs_retake"
            messageCode = if (!dispDet) "retry_display_not_detected" else "retry_display_not_recognized"
            warnings.put(if (!dispDet) "display_not_detected" else "display_not_recognized")
        } else if (inferenceConf < retryBelow) {
            status = "needs_retake"
            messageCode = "retry_low_confidence"
            warnings.put(if (!dispOk) "display_low_confidence" else "inference_retry")
        } else if (!dispOk) {
            status = "low_confidence"
            messageCode = "review_display"
            warnings.put("display_low_confidence")
        } else if (!serDet) {
            status = "low_confidence"
            messageCode = "review_serial_not_detected"
            warnings.put("serial_not_detected")
        } else if (!serOk) {
            status = "low_confidence"
            messageCode = "review_serial"
            warnings.put("serial_low_confidence")
        } else if (oriAmbiguous) {
            status = "low_confidence"
            messageCode = "review_orientation_ambiguous"
        } else {
            status = "ok"
        }

        val action = when (status) {
            "ok" -> {
                messageCode = "accept"
                "accept"
            }
            "needs_retake" -> "retry"
            else -> "review"
        }

        // Retry: suppress every published value, keeping provisional digits.
        if (action == "retry") {
            for (fieldOut in listOf(dispOut, serOut)) {
                val st = fieldOut.optString("status")
                if (st == "ok" || st == "low_confidence") {
                    fieldOut.put("accepted", false)
                    fieldOut.put("status", "low_confidence")
                    fieldOut.put("value_str", "")
                    fieldOut.put("value", JSONObject.NULL)
                    fieldOut.put("text", fieldOut.optString("digits", ""))
                } else {
                    fieldOut.put("value_str", "")
                    fieldOut.put("value", JSONObject.NULL)
                }
            }
            dispOk = false
            serOk = false
        }

        val confidencePublic = JSONObject()
        confidencePublic.put("inference", PyMath.round(inferenceConf, 5))
        confidencePublic.put("orientation", PyMath.round(oriConf, 5))
        confidencePublic.put("display", PyMath.round(displayConf, 5))
        confidencePublic.put("retry_below", PyMath.round(retryBelow, 4))

        val detectionsPublic = JSONObject()
        for ((name, det) in detByName) {
            val x1 = det.xyxy[0]; val y1 = det.xyxy[1]; val x2 = det.xyxy[2]; val y2 = det.xyxy[3]
            detectionsPublic.put(
                name,
                JSONObject()
                    .put("box", JSONArray(listOf(PyMath.round(x1, 2), PyMath.round(y1, 2), PyMath.round(x2, 2), PyMath.round(y2, 2))))
                    .put(
                        "box_norm",
                        JSONArray(
                            listOf(
                                PyMath.round(x1 / imgUp.cols(), 6), PyMath.round(y1 / imgUp.rows(), 6),
                                PyMath.round(x2 / imgUp.cols(), 6), PyMath.round(y2 / imgUp.rows(), 6),
                            ),
                        ),
                    )
                    .put("conf", PyMath.round(det.conf.toDouble(), 4)),
            )
        }

        val imageObj = JSONObject()
        imageObj.put("input_width", inputW)
        imageObj.put("input_height", inputH)
        imageObj.put("width", imgUp.cols())
        imageObj.put("height", imgUp.rows())
        imageObj.put("orientation_applied", k * 90)
        imageObj.put("orientation", oriInfo)

        val filters = JSONObject()
        filters.put("detector", JSONArray(detRes.ops))
        filters.put("display", dispOut.optJSONArray("filters") ?: JSONArray())
        filters.put("serial", serOut.optJSONArray("filters") ?: JSONArray())

        val result = JSONObject()
        result.put("schema_version", "1.0")
        result.put("status", status)
        result.put("action", action)
        result.put("message_code", messageCode)
        result.put("confidence", confidencePublic)
        result.put("source", source)
        result.put("image", imageObj)
        result.put("quality", quality.toJson())
        result.put("filters_applied", filters)
        result.put("detector_filters", JSONArray(detRes.ops))
        result.put("detections", detectionsPublic)
        result.put("display", dispOut)
        result.put("serial", serOut)
        result.put("warnings", warnings)
        result.put("versions", versions())
        result.put("timings_ms", timings)
        imgUp.release()
        return result
    }

    private fun msSince(t0: Long): Double = round1((System.nanoTime() - t0) / 1_000_000.0)

    private fun round1(v: Double): Double = PyMath.round(v, 1)

    private fun versions(): JSONObject {
        val v = JSONObject()
        v.put("engine", cfg.s("engine.version", "1.0.0"))
        v.put("schema", "1.0")
        v.put("detector", "v3_960_one2many_onnx")
        v.put("ocr", "PP-OCRv5_en_rec_mobile_onnx")
        v.put("ocr_rec_only", "PP-OCRv5_en_rec_mobile_onnx")
        v.put("orientation", "orientation_4class_onnx")
        v.put("slot_cnn", "slot_digit_cnn_onnx")
        v.put("config_sha256_12", configHash)
        return v
    }

    // ============================================================= orientation
    private fun softmax4(zIn: DoubleArray): DoubleArray {
        val z = zIn.copyOfRange(0, 4)
        val mx = z.max()
        var sum = 0.0
        for (i in 0 until 4) {
            z[i] = exp(z[i] - mx)
            sum += z[i]
        }
        for (i in 0 until 4) z[i] /= sum
        return z
    }

    private fun redFractions(crop: Mat): Pair<Double, Double> {
        val bgr = ImageOps.bgr3(crop)
        val hsv = Mat()
        Imgproc.cvtColor(bgr, hsv, Imgproc.COLOR_BGR2HSV)
        val m1 = Mat()
        val m2 = Mat()
        Core.inRange(hsv, Scalar(0.0, 70.0, 50.0), Scalar(12.0, 255.0, 255.0), m1)
        Core.inRange(hsv, Scalar(168.0, 70.0, 50.0), Scalar(180.0, 255.0, 255.0), m2)
        val m = Mat()
        Core.bitwise_or(m1, m2, m)
        val w = m.cols()
        val h = m.rows()
        if (w < 2) {
            hsv.release(); m1.release(); m2.release(); m.release()
            return Pair(0.0, 0.0)
        }
        val mid = w / 2
        var rightCount = 0
        var leftCount = 0
        val row = ByteArray(w)
        for (y in 0 until h) {
            m.get(y, 0, row)
            for (x in 0 until w) {
                if (row[x].toInt() != 0) {
                    if (x < mid) leftCount++ else rightCount++
                }
            }
        }
        hsv.release(); m1.release(); m2.release(); m.release()
        val left = leftCount.toDouble() / (h * mid).toDouble()
        val right = rightCount.toDouble() / (h * (w - mid)).toDouble()
        return Pair(left, right)
    }

    private fun slotLegibilityScore(tight: Mat): Double {
        val mech = "ocr.display.mechanical"
        val n = cfg.i("$mech.slots", 8)
        val y0f = cfg.d("$mech.y_start", 0.14)
        val y1f = cfg.d("$mech.y_end", 0.86)
        val widthFrac = cfg.d("$mech.slot_width_frac", 0.92)
        val xStart = 0.08
        val span = 0.88
        val img = ImageOps.bgr3(tight)
        val h = img.rows()
        val w = img.cols()
        val y0 = max(0, PyMath.roundInt(y0f * h))
        val y1 = min(h, PyMath.roundInt(y1f * h))
        if (y1 - y0 < 4 || w < 16) return 0.0
        val pitch = span / n
        val sw = pitch * widthFrac
        val crops = ArrayList<Mat>()
        for (i in 0 until n) {
            val cx = xStart + pitch * (i + 0.5)
            val sx1 = max(0, PyMath.roundInt((cx - sw / 2.0) * w))
            val sx2 = min(w, PyMath.roundInt((cx + sw / 2.0) * w))
            if (sx2 - sx1 < 3) return 0.0
            crops.add(img.submat(org.opencv.core.Rect(sx1, y0, sx2 - sx1, y1 - y0)).clone())
        }
        val preds = slotCnn.classifyBatch(crops)
        crops.forEach { it.release() }
        if (preds.isEmpty()) return 0.0
        var sum = 0.0
        for (p in preds) {
            val sp = p.stateProbs
            val dp = p.digitProbs
            val pp = p.pairProbs
            sum += max(sp[0] * dp.max(), 0.85 * sp[1] * pp.max())
        }
        return sum / preds.size
    }

    private data class CueResult(val info: JSONObject, val extra: DoubleArray)

    private fun orientationCues(img: Mat, cand: Int, ocfg: EngineConfig): CueResult {
        val wcfg = cfg.doubleMap("orientation.evidence_weights")
        val imgC = ImageOps.rotateCorrect(img, cand)
        val dets = detector.detect(imgC)
        val by = LinkedHashMap<String, Detection>()
        for (d in dets) by[d.name] = d
        val disp = by["display"]
        val ser = by["serial"]
        val info = JSONObject()
        info.put("candidate", cand)
        val extra = DoubleArray(4)

        if (disp != null) {
            val w = wcfg["det_display"] ?: 1.5
            val v = w * disp.conf.toDouble()
            extra[cand] += v
            info.put(
                "det_display",
                JSONObject().put("vote", cand).put("conf", PyMath.round(disp.conf.toDouble(), 4)).put("log_odds", PyMath.round(v, 3)),
            )
        }
        if (ser != null) {
            val w = wcfg["det_serial"] ?: 2.0
            val v = w * ser.conf.toDouble()
            extra[cand] += v
            info.put(
                "det_serial",
                JSONObject().put("vote", cand).put("conf", PyMath.round(ser.conf.toDouble(), 4)).put("log_odds", PyMath.round(v, 3)),
            )
        }

        val padX = cfg.d("crop.display_pad_x", 0.10)
        val padY = cfg.d("crop.display_pad_y", 0.10)
        if (disp != null) {
            val tight = ImageOps.paddedCrop(imgC, disp.xyxy, 0.0, 0.0, "display_tight").image
            val padded = ImageOps.paddedCrop(imgC, disp.xyxy, padX, padY, "display_padded").image
            val (leftF, rightF) = redFractions(tight)
            val minArea = cfg.d("orientation.red_cue_min_area", 0.015)
            if (rightF >= minArea && rightF > 1.6 * leftF + 0.01) {
                val w = (wcfg["red_cue"] ?: 1.5) * min(1.0, rightF / max(1e-6, 2.0 * minArea))
                extra[cand] += w
                info.put(
                    "red_cue",
                    JSONObject().put("vote", cand).put("left", PyMath.round(leftF, 4)).put("right", PyMath.round(rightF, 4))
                        .put("log_odds", PyMath.round(w, 3)),
                )
            }
            // line_cls cue intentionally removed: ppocr_cls model is not shipped in the 4-model app.
            val leg = slotLegibilityScore(tight)
            if (leg >= 0.50) {
                val w = (wcfg["slot_legibility"] ?: 2.0) * leg
                extra[cand] += w
                info.put(
                    "slot_legibility",
                    JSONObject().put("vote", cand).put("score", PyMath.round(leg, 4)).put("log_odds", PyMath.round(w, 3)),
                )
            }
            tight.release(); padded.release()
        }

        if (ser != null) {
            val minD = cfg.i("ocr.serial.min_digits", 8)
            val maxD = cfg.i("ocr.serial.max_digits", 16)
            val serMin = cfg.d("orientation.evidence_serial_min_conf", 0.75)
            val crop = ImageOps.paddedCrop(
                imgC, ser.xyxy, cfg.d("crop.serial_pad_x", 0.12), cfg.d("crop.serial_pad_y", 0.30), "serial",
            ).image
            var bestConf = -1.0
            var bestText = ""
            var found = false
            val variants = listOf(emptyList<String>(), listOf("grayscale", "clahe:2.0"))
            for (ops in variants) {
                val proc: Mat = try {
                    ImageOps.bgr3(if (ops.isNotEmpty()) Preprocess.applyOps(crop, ops) else crop)
                } catch (_: Exception) {
                    continue
                }
                val (up, _) = Preprocess.upscaleToMinSide(
                    proc, cfg.i("ocr.serial.upscale_min_height", 72), cfg.d("ocr.serial.max_upscale", 3.0),
                )
                val (text, c) = rec.recognize(up)
                val cs = Postprocess.cleanSerial(text, minD, maxD)
                if (cs.getBoolean("valid") && c >= serMin && (!found || c > bestConf)) {
                    bestConf = c
                    bestText = cs.getString("text")
                    found = true
                    if (c >= 0.93) break
                }
            }
            if (found) {
                val w = (wcfg["serial_ocr"] ?: 2.0) * bestConf
                extra[cand] += w
                info.put(
                    "serial_ocr",
                    JSONObject().put("vote", cand).put("digits", bestText).put("conf", PyMath.round(bestConf, 4))
                        .put("log_odds", PyMath.round(w, 3)),
                )
            }
            crop.release()
        }
        imgC.release()
        return CueResult(info, extra)
    }

    private fun argsortDesc(a: DoubleArray): IntArray =
        a.indices.sortedWith(compareByDescending<Int> { a[it] }).toIntArray()

    private fun resolveOrientation(img: Mat): Pair<JSONObject, Int> {
        val ocfg = "orientation"
        // Build info dict from classifier result.
        val cls = orientation.classifyBgr(img)
        val info = JSONObject()
        info.put("available", true)
        info.put("k", cls.k)
        info.put("degrees", cls.degrees)
        info.put("confidence", PyMath.round(cls.confidence, 5))
        info.put("margin", PyMath.round(cls.margin, 5))
        info.put("probs", cls.roundedProbs())
        info.put("temperature", cls.temperature)
        info.put("method", "classifier")
        info.put("ambiguous", false)
        info.put("evidence", JSONObject())

        val roundedRaw = DoubleArray(4) { PyMath.round(cls.probs[it], 5) }
        val rawProbs = roundedRaw
        var order = argsortDesc(rawProbs)
        val k = order[0]
        val top = rawProbs[order[0]]
        val margin = rawProbs[order[0]] - rawProbs[order[1]]
        val fastProb = cfg.d("$ocfg.fast_prob", 0.95)
        val fastMargin = cfg.d("$ocfg.fast_margin", 0.55)
        val ttaOn = cfg.b("$ocfg.tta", true)
        val evidenceOn = cfg.b("$ocfg.evidence_enabled", true)
        val overrideMargin = cfg.d("$ocfg.evidence_override_margin", 1.0)
        val conflictMin = cfg.d("$ocfg.evidence_flip_min", 0.60)
        val acceptProb = cfg.d("$ocfg.accept_prob", 0.80)
        val acceptMargin = cfg.d("$ocfg.accept_margin", 0.30)
        val ambiguousMargin = cfg.d("$ocfg.ambiguous_margin", 0.20)

        // 1) fast path with cheap contradiction guard when k != 0
        if (top >= fastProb && margin >= fastMargin) {
            val fastK = k
            var conflict = false
            if (fastK != 0 && evidenceOn) {
                val c0 = orientationCues(img, 0, cfg)
                val ck = orientationCues(img, fastK, cfg)
                val v0 = c0.extra[0]
                val vk = ck.extra[fastK]
                if (v0 >= conflictMin && v0 >= vk + overrideMargin) {
                    conflict = true
                    info.put(
                        "fast_conflict",
                        JSONObject().put("k_fast", fastK).put("fast_conf", PyMath.round(top, 5))
                            .put("votes_0", PyMath.round(v0, 3)).put("votes_k", PyMath.round(vk, 3)),
                    )
                }
            }
            if (!conflict) {
                info.put("k", k)
                info.put("degrees", k * 90)
                info.put("confidence", PyMath.round(top, 5))
                info.put("margin", PyMath.round(margin, 5))
                info.put("method", "classifier_fast")
                return Pair(info, k)
            }
        }

        // 2) 4-rotation TTA
        var prior = rawProbs
        if (ttaOn) {
            val rots = (0 until 4).map { ImageOps.rotateClockwise(img, it) }
            val pj = orientation.probabilitiesBatch(rots)
            prior = OrientationClassifier.ttaAverage(pj)
            info.put("tta_probs", JSONArray(prior.map { PyMath.round(it, 5) }))
            rots.forEach { it.release() }
        }
        info.put("probs", JSONArray(prior.map { PyMath.round(it, 5) }))
        order = argsortDesc(prior)
        val ttaK = order[0]
        val ttaConf = prior[ttaK]
        val ttaMargin = prior[ttaK] - prior[order[1]]
        if (ttaOn && ttaConf >= acceptProb && ttaMargin >= acceptMargin && !info.has("fast_conflict")) {
            info.put("k", ttaK)
            info.put("degrees", ttaK * 90)
            info.put("confidence", PyMath.round(ttaConf, 5))
            info.put("margin", PyMath.round(ttaMargin, 5))
            info.put("method", "classifier_tta")
            return Pair(info, ttaK)
        }

        // 3) independent evidence fused as log-odds with TTA prior
        if (evidenceOn) {
            // TTA was not decisive (otherwise we returned above): score all four
            // rotations with independent detector/OCR cues. Restricting evidence to
            // the TTA top-2 hides the true upright rotation when TTA is wrong.
            val cands = EngineRescuePolicy.rotationEvidenceCandidates(order.toList())
            val evReport = JSONObject()
            val votesTotal = DoubleArray(4)
            for (cand in cands) {
                val cue = orientationCues(img, cand, cfg)
                evReport.put(cand.toString(), cue.info)
                for (idx in 0 until 4) votesTotal[idx] += cue.extra[idx]
            }
            var eK = 0
            for (i in 1 until 4) if (votesTotal[i] > votesTotal[eK]) eK = i
            val eWinner = votesTotal[eK]
            val sortedVotes = votesTotal.sorted()
            val eRunner = sortedVotes[2]
            info.put("evidence", evReport)
            val evVotes = JSONObject()
            for (i in 0 until 4) evVotes.put(i.toString(), PyMath.round(votesTotal[i], 3))
            info.put("evidence_votes", evVotes)
            if (eK != ttaK && eWinner >= conflictMin && eWinner >= eRunner + overrideMargin) {
                val diff = eWinner - eRunner
                val conf = min(0.97, 1.0 - 0.5 * exp(-diff))
                val others = (1.0 - conf) / 3.0
                val probs = doubleArrayOf(others, others, others, others)
                probs[eK] = conf
                info.put("probs", JSONArray(probs.map { PyMath.round(it, 5) }))
                info.put("k", eK)
                info.put("degrees", eK * 90)
                info.put("confidence", PyMath.round(conf, 5))
                info.put("margin", PyMath.round(conf - others, 5))
                info.put("method", "evidence_override")
                info.put("ambiguous", !(conf >= acceptProb))
                return Pair(info, eK)
            }
            val logPrior = DoubleArray(4) { ln(prior[it].coerceIn(1e-4, 1.0)) }
            val fusedIn = DoubleArray(4) { logPrior[it] + votesTotal[it] }
            val fused = softmax4(fusedIn)
            val fOrder = argsortDesc(fused)
            val fK = fOrder[0]
            val fConf = fused[fK]
            val fMargin = fused[fK] - fused[fOrder[1]]
            info.put("fused_probs", JSONArray(fused.map { PyMath.round(it, 5) }))
            if (fK != ttaK && votesTotal[fK] < votesTotal[ttaK] + conflictMin) {
                info.put("k", ttaK)
                info.put("degrees", ttaK * 90)
                info.put("confidence", PyMath.round(ttaConf, 5))
                info.put("margin", PyMath.round(ttaMargin, 5))
                info.put("method", "evidence_conflict")
                info.put("ambiguous", true)
                return Pair(info, ttaK)
            }
            info.put("probs", JSONArray(fused.map { PyMath.round(it, 5) }))
            if (fConf >= acceptProb && fMargin >= ambiguousMargin) {
                info.put("k", fK)
                info.put("degrees", fK * 90)
                info.put("confidence", PyMath.round(fConf, 5))
                info.put("margin", PyMath.round(fMargin, 5))
                info.put("method", "evidence")
                info.put("ambiguous", false)
                return Pair(info, fK)
            }
            info.put("k", fK)
            info.put("degrees", fK * 90)
            info.put("confidence", PyMath.round(fConf, 5))
            info.put("margin", PyMath.round(fMargin, 5))
            info.put("method", "evidence_ambiguous")
            info.put("ambiguous", true)
            return Pair(info, fK)
        }

        // 4) not decisive and evidence disabled
        val ambiguous = ttaConf < acceptProb || ttaMargin < ambiguousMargin
        info.put("k", ttaK)
        info.put("degrees", ttaK * 90)
        info.put("confidence", PyMath.round(ttaConf, 5))
        info.put("margin", PyMath.round(ttaMargin, 5))
        info.put("method", if (ambiguous) "classifier_tta_ambiguous" else "classifier_tta")
        info.put("ambiguous", ambiguous)
        return Pair(info, ttaK)
    }

    // =============================================================== detection
    private data class DetRes(val dets: List<Detection>, val ops: List<String>, val trace: List<JSONObject>)

    private fun detectionScore(dets: List<Detection>): Double {
        val by = LinkedHashMap<String, Detection>()
        for (d in dets) by[d.name] = d
        var score = 0.0
        for (name in listOf("display", "serial")) {
            val d = by[name]
            if (d != null) score += 1.0 + 0.5 * d.conf.toDouble()
        }
        return score
    }

    private fun detectWithRescue(imgUp: Mat, quality: QualityResult, conf: Float?): DetRes {
        val rescueConf = cfg.d("detector.rescue_conf", 0.55)
        val baseDets = detector.detect(imgUp, conf)
        val trace = ArrayList<JSONObject>()
        val by = LinkedHashMap<String, Detection>()
        for (d in baseDets) by[d.name] = d
        fun detMap(dets: List<Detection>): JSONObject {
            val m = JSONObject()
            for (d in dets) m.put(d.name, PyMath.round(d.conf.toDouble(), 4))
            return m
        }
        trace.add(JSONObject().put("stage", "raw").put("ops", JSONArray()).put("detections", detMap(baseDets)))
        var bestDets = baseDets
        var bestScore = detectionScore(baseDets)
        var bestOps: List<String> = emptyList()
        val needRescue = !by.containsKey("display") || by["display"]!!.conf.toDouble() < rescueConf || !by.containsKey("serial")
        // fixed_ops is empty in production config (ablation only): ignored.
        if (cfg.b("detector.adaptive_rescue", true) && needRescue) {
            val rescue = Preprocess.rescueOps(quality, cfg)
            if (rescue != null) {
                val filtered = ImageOps.bgr3(Preprocess.applyOps(imgUp, rescue.ops))
                val dets2 = detector.detect(filtered, conf)
                filtered.release()
                val score2 = detectionScore(dets2)
                trace.add(
                    JSONObject().put("stage", "rescue:${rescue.flag}").put("ops", JSONArray(rescue.ops)).put("detections", detMap(dets2)),
                )
                if (score2 > bestScore + 0.08) {
                    bestDets = dets2
                    bestScore = score2
                    bestOps = rescue.ops
                }
            }
        }
        return DetRes(bestDets, bestOps, trace)
    }

    // ================================================================ zoom rescue
    private data class ZoomView(val name: String, val x0: Int, val y0: Int, val x1: Int, val y1: Int)

    private fun iouBox(a: DoubleArray, b: DoubleArray): Double {
        val xx1 = max(a[0], b[0]); val yy1 = max(a[1], b[1])
        val xx2 = min(a[2], b[2]); val yy2 = min(a[3], b[3])
        val inter = max(0.0, xx2 - xx1) * max(0.0, yy2 - yy1)
        val ua = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1]) +
            max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1]) - inter
        return inter / max(1e-9, ua)
    }

    private fun zoomViews(img: Mat, includeCenter: Boolean): List<ZoomView> {
        val h = img.rows(); val w = img.cols()
        fun mk(name: String, fx0: Double, fy0: Double, fx1: Double, fy1: Double): ZoomView =
            ZoomView(
                name,
                max(0, PyMath.roundInt(fx0 * w)), max(0, PyMath.roundInt(fy0 * h)),
                min(w, PyMath.roundInt(fx1 * w)), min(h, PyMath.roundInt(fy1 * h)),
            )
        val views = ArrayList<ZoomView>()
        views.add(mk("top_center_40", 0.30, 0.0, 0.70, 0.40))
        views.add(mk("top_right_50", 0.50, 0.0, 1.0, 0.50))
        if (includeCenter) views.add(mk("center_45", 0.275, 0.275, 0.725, 0.725))
        return views
    }

    /** Low-threshold detector sweep over 2x-zoom overlapping views. Returns (dets, view names). */
    private fun detectZoomCandidates(imgUp: Mat, includeCenter: Boolean): Pair<List<Detection>, List<String>> {
        val conf = cfg.d("detector.zoom_rescue_conf", 0.005).toFloat()
        val raw = ArrayList<Detection>()
        val used = ArrayList<String>()
        for (v in zoomViews(imgUp, includeCenter)) {
            val vw = v.x1 - v.x0; val vh = v.y1 - v.y0
            if (vw < 32 || vh < 32) continue
            val view = imgUp.submat(Rect(v.x0, v.y0, vw, vh))
            val dets = try {
                detector.detect(view, conf)
            } finally {
                view.release()
            }
            used.add(v.name)
            for (d in dets) {
                val b = d.xyxy
                // Drop boxes clipped by the view border (partial serial suffixes are noise).
                val m = 1.5
                if (b[0] <= m || b[1] <= m || b[2] >= vw - m || b[3] >= vh - m) continue
                val mb = doubleArrayOf(b[0] + v.x0, b[1] + v.y0, b[2] + v.x0, b[3] + v.y0)
                if (mb[2] - mb[0] < 4.0 || mb[3] - mb[1] < 4.0) continue
                raw.add(Detection(d.clsId, d.name, d.conf, mb))
            }
        }
        val out = ArrayList<Detection>()
        for (d in raw.sortedByDescending { it.conf }) {
            if (out.none { it.name == d.name && iouBox(it.xyxy, d.xyxy) > 0.6 }) out.add(d)
        }
        return Pair(out, used)
    }

    // ================================================================== display
    private fun candidatePublic(c: JSONObject): JSONObject {
        val keep = listOf(
            "raw_text", "digits", "text", "value_str", "value", "conf", "effective_conf",
            "method", "filters", "valid", "accepted", "min_conf", "grid",
        )
        val o = JSONObject()
        for (k in keep) if (c.has(k)) o.put(k, c.get(k))
        return o
    }

    private fun readDisplay(imgUp: Mat, det: Detection?): JSONObject {
        val raw = cfg
        val ocfg = "ocr.display"
        val dp = cfg.i("validation.decimal_places", 3)
        val minD = cfg.i("validation.display_min_digits", 7)
        val maxD = cfg.i("validation.display_max_digits", 8)
        val minConf = cfg.d("$ocfg.min_conf", 0.70)
        val fbMin = cfg.d("$ocfg.fallback_min_conf", 0.88)
        val reqD = cfg.i("$ocfg.required_digits", 8)

        val base = JSONObject()
        base.put("status", "missing")
        base.put("box", JSONObject.NULL)
        base.put("box_norm", JSONObject.NULL)
        base.put("det_conf", JSONObject.NULL)
        base.put("raw_text", "")
        base.put("digits", "")
        base.put("text", "")
        base.put("value_str", "")
        base.put("value", JSONObject.NULL)
        base.put("ocr_conf", 0.0)
        base.put("effective_conf", 0.0)
        base.put("method", JSONObject.NULL)
        base.put("filters", JSONArray())
        base.put("accepted", false)
        base.put("valid", false)
        base.put("candidates", JSONArray())
        base.put("wheels", JSONArray())
        base.put("last_wheel_estimated", false)
        base.put("transition_slots", 0)
        base.put("carry_ok", JSONObject.NULL)
        base.put("split", false)
        base.put("used_cnn", false)
        if (det == null) return base

        val x1 = det.xyxy[0]; val y1 = det.xyxy[1]; val x2 = det.xyxy[2]; val y2 = det.xyxy[3]
        val h = imgUp.rows(); val w = imgUp.cols()
        base.put("box", JSONArray(listOf(PyMath.round(x1, 2), PyMath.round(y1, 2), PyMath.round(x2, 2), PyMath.round(y2, 2))))
        base.put(
            "box_norm",
            JSONArray(listOf(PyMath.round(x1 / w, 6), PyMath.round(y1 / h, 6), PyMath.round(x2 / w, 6), PyMath.round(y2 / h, 6))),
        )
        base.put("det_conf", PyMath.round(det.conf.toDouble(), 4))

        val tight = ImageOps.paddedCrop(imgUp, det.xyxy, 0.0, 0.0, "display_tight").image
        val padded = ImageOps.paddedCrop(
            imgUp, det.xyxy, cfg.d("crop.display_pad_x", 0.10), cfg.d("crop.display_pad_y", 0.10), "display_padded",
        ).image
        val tightQ = Quality.analyzeQuality(tight, cfg)
        base.put("crop_quality", JSONObject().put("overall", tightQ.overall).put("flags", JSONArray(tightQ.flags)))

        val candidates = ArrayList<JSONObject>()
        var mechCandidate: JSONObject? = null

        // ---- (a) mechanical wheel slots
        if (cfg.b("$ocfg.mechanical.enabled", true) && tight.rows() > 0 && tight.cols() > 0) {
            val mech = mechReader.read(tight, cfg)
            val allValid = mech.allValid
            val rawDigits = mech.digits
            val conf = mech.meanConf
            val minSlot = mech.minConf
            val valid: Boolean
            val digits: String
            val valueStr: String
            val value: Any?
            val penalty: Double
            if (allValid) {
                val cd = Postprocess.cleanDisplay(rawDigits, dp, minD, maxD)
                valid = cd.getBoolean("valid")
                digits = cd.getString("digits")
                valueStr = cd.getString("value_str")
                value = if (cd.isNull("value")) null else cd.get("value")
                penalty = cd.getDouble("penalty")
            } else {
                valid = false
                digits = rawDigits
                valueStr = ""
                value = null
                penalty = 1.0
            }
            val eff = if (valid) conf * penalty else conf * 0.5
            val used = mech.variantsUsed
            val filters = if (used.isNotEmpty()) listOf("raw") + used else listOf("raw")
            val mc = JSONObject()
            mc.put("raw_text", rawDigits)
            mc.put("digits", digits)
            mc.put("text", if (valueStr.isNotEmpty()) valueStr else digits)
            mc.put("value_str", valueStr)
            mc.put("value", if (value == null) JSONObject.NULL else value)
            mc.put("conf", PyMath.round(conf, 4))
            mc.put("effective_conf", PyMath.round(eff, 4))
            mc.put("method", "mechanical_slots")
            mc.put("filters", JSONArray(filters))
            mc.put("valid", valid)
            mc.put("accepted", false)
            mc.put("min_conf", PyMath.round(minSlot, 4))
            mc.put("grid", JSONArray(listOf(mech.grid[0], mech.grid[1])))
            mc.put("wheels", mech.wheels)
            mc.put("last_wheel_estimated", mech.lastWheelEstimated)
            mc.put("transition_slots", mech.transitionSlots)
            mc.put("carry_ok", mech.carryOk)
            mc.put("split", mech.split)
            mc.put("used_cnn", mech.usedCnn)
            val accepted = mech.accepted && valid && digits.length == reqD && eff >= minConf
            mc.put("accepted", accepted)
            mechCandidate = mc
            candidates.add(mc)
            if (accepted) return finalizeDisplay(base, candidates, mc)
        }

        // ---- (b) whole-line rec-only fallback
        if (cfg.b("$ocfg.line_fallback", true)) {
            val cropMap = linkedMapOf("tight" to tight, "padded" to padded)
            val lineVariants = ArrayList<Pair<String, List<String>>>()
            lineVariants.add(Pair("raw", emptyList()))
            if (cfg.b("$ocfg.line_variants", true)) {
                val groups = Preprocess.cropVariantOps(tightQ, cfg, "display")
                if (groups.isNotEmpty()) lineVariants.add(Pair("variant", groups[0].ops))
            }
            val maxCrops = cfg.i("$ocfg.line_max_crops", 2)
            val lineCrops = cfg.strList("$ocfg.line_crops") ?: listOf("tight", "padded")
            for (cname in lineCrops.take(maxCrops)) {
                val cimg = cropMap[cname] ?: continue
                if (cname == "padded" && candidates.any { it.optBoolean("valid", false) }) break
                for ((_, ops) in lineVariants) {
                    val proc: Mat = try {
                        ImageOps.bgr3(if (ops.isNotEmpty()) Preprocess.applyOps(cimg, ops) else cimg)
                    } catch (_: Exception) {
                        continue
                    }
                    if (cfg.b("$ocfg.use_rec_only", true)) {
                        val (text, conf) = rec.recognize(proc)
                        if (text.isNotEmpty()) {
                            val cd = Postprocess.cleanDisplay(text, dp, minD, maxD)
                            val valid = cd.getBoolean("valid")
                            val eff = if (valid) conf * cd.getDouble("penalty") else conf * 0.5
                            val accepted = valid && cd.getString("digits").length == reqD && eff >= fbMin && ops.isEmpty()
                            val cand = JSONObject()
                            cand.put("raw_text", text)
                            cand.put("digits", cd.getString("digits"))
                            cand.put("text", if (valid) cd.getString("value_str") else cd.getString("digits"))
                            cand.put("value_str", if (valid) cd.getString("value_str") else "")
                            cand.put("value", if (valid && !cd.isNull("value")) cd.get("value") else JSONObject.NULL)
                            cand.put("conf", PyMath.round(conf, 4))
                            cand.put("effective_conf", PyMath.round(eff, 4))
                            cand.put("method", "rec_only:$cname")
                            cand.put("filters", JSONArray(if (ops.isNotEmpty()) ops else listOf("raw")))
                            cand.put("valid", valid)
                            cand.put("accepted", accepted)
                            candidates.add(cand)
                        }
                    }
                    if (proc !== cimg) proc.release()
                    if (candidates.any { it.optBoolean("accepted", false) }) break
                }
                if (candidates.any { it.optBoolean("accepted", false) }) break
            }
            // det_rec fallback intentionally removed (4-model engine).
        }

        val acceptedCands = candidates.filter { it.optBoolean("accepted", false) }
        if (acceptedCands.isNotEmpty()) {
            val best = acceptedCands.maxByOrNull { it.optDouble("effective_conf", 0.0) }!!
            return finalizeDisplay(base, candidates, best)
        }
        val validCands = candidates.filter { it.optBoolean("valid", false) }
        val best: JSONObject = when {
            mechCandidate != null && mechCandidate.optBoolean("valid", false) -> mechCandidate
            validCands.isNotEmpty() -> validCands.maxByOrNull { it.optDouble("effective_conf", 0.0) }!!
            candidates.isNotEmpty() -> candidates.maxByOrNull { it.optDouble("effective_conf", 0.0) }!!
            else -> return base
        }
        return finalizeDisplay(base, candidates, best)
    }

    private fun finalizeDisplay(base: JSONObject, candidates: List<JSONObject>, best: JSONObject): JSONObject {
        var accepted = best.optBoolean("accepted", false)
        val digits = best.optString("digits", "")
        val reqD = cfg.i("ocr.display.required_digits", 8)
        if (digits.length != reqD) accepted = false
        val valueStr = if (accepted) best.optString("value_str", "") else ""
        base.put("raw_text", best.optString("raw_text", ""))
        base.put("digits", digits)
        base.put("text", if (accepted) valueStr else digits)
        base.put("value_str", valueStr)
        base.put("value", if (accepted && best.has("value") && !best.isNull("value")) best.get("value") else JSONObject.NULL)
        base.put("ocr_conf", PyMath.round(best.optDouble("conf", 0.0), 4))
        base.put("effective_conf", PyMath.round(best.optDouble("effective_conf", 0.0), 4))
        base.put("method", if (best.has("method")) best.get("method") else JSONObject.NULL)
        base.put("filters", best.optJSONArray("filters") ?: JSONArray())
        base.put("accepted", accepted)
        base.put("valid", best.optBoolean("valid", false))
        val sortedCands = candidates.sortedWith(
            compareByDescending<JSONObject> { it.optBoolean("accepted", false) }
                .thenByDescending { it.optBoolean("valid", false) }
                .thenByDescending { it.optDouble("effective_conf", 0.0) },
        ).take(5)
        val pub = JSONArray()
        for (c in sortedCands) pub.put(candidatePublic(c))
        base.put("candidates", pub)
        if (best.has("grid") && !best.isNull("grid")) {
            base.put("slot_grid", best.get("grid"))
            base.put("min_slot_conf", if (best.has("min_conf")) best.get("min_conf") else JSONObject.NULL)
        }
        base.put("wheels", best.optJSONArray("wheels") ?: JSONArray())
        base.put("last_wheel_estimated", best.optBoolean("last_wheel_estimated", false))
        base.put("transition_slots", best.optInt("transition_slots", 0))
        base.put("carry_ok", if (best.has("carry_ok")) best.get("carry_ok") else JSONObject.NULL)
        base.put("split", best.optBoolean("split", false))
        base.put("used_cnn", best.optBoolean("used_cnn", false))
        base.put("status", if (accepted) "ok" else "low_confidence")
        return base
    }

    // =================================================================== serial
    private fun readSerial(
        imgUp: Mat,
        det: Detection?,
        rescueDets: List<Detection>,
        detMap: MutableMap<String, Detection>,
    ): JSONObject {
        val ocfg = "ocr.serial"
        val minConf = cfg.d("$ocfg.min_conf", 0.80)
        val minD = cfg.i("$ocfg.min_digits", 8)
        val maxD = cfg.i("$ocfg.max_digits", 16)
        val upscaleMinH = cfg.i("$ocfg.upscale_min_height", 72)
        val maxUp = cfg.d("$ocfg.max_upscale", 3.0)
        val zoomMinDigits = cfg.i("$ocfg.zoom_rescue_min_digits", 10)
        val zoomMinHeightFrac = cfg.d("$ocfg.zoom_rescue_min_height_frac", 0.02)
        val zoomMinWidthFrac = cfg.d("$ocfg.zoom_rescue_min_width_frac", 0.03)
        val zoomMinAspect = cfg.d("$ocfg.zoom_rescue_min_aspect", 1.5)
        val imgH = imgUp.rows().toDouble()
        val imgW = imgUp.cols().toDouble()
        val base = JSONObject()
        base.put("status", "missing")
        base.put("box", JSONObject.NULL)
        base.put("box_norm", JSONObject.NULL)
        base.put("det_conf", JSONObject.NULL)
        base.put("raw_text", "")
        base.put("text", "")
        base.put("digits", "")
        base.put("value_str", "")
        base.put("value", JSONObject.NULL)
        base.put("ocr_conf", 0.0)
        base.put("effective_conf", 0.0)
        base.put("method", JSONObject.NULL)
        base.put("filters", JSONArray())
        base.put("accepted", false)
        base.put("valid", false)
        base.put("candidates", JSONArray())

        // Primary detector box keeps the calibrated pipeline; zoom-rescue boxes
        // are evaluated with tight padding because they are already local crops.
        val evalList = ArrayList<Pair<Detection, Boolean>>()
        if (det != null) evalList.add(Pair(det, false))
        for (rd in rescueDets) {
            val bw = rd.xyxy[2] - rd.xyxy[0]
            val bh = rd.xyxy[3] - rd.xyxy[1]
            // Reject tiny watermark/logo boxes that low-threshold zoom sweeps pick up.
            if (!EngineRescuePolicy.zoomSerialBoxEligible(
                    bw, bh, imgW, imgH, zoomMinHeightFrac, zoomMinWidthFrac, zoomMinAspect,
                )
            ) continue
            if (evalList.any { iouBox(it.first.xyxy, rd.xyxy) > 0.5 }) continue
            evalList.add(Pair(rd, true))
        }
        if (evalList.isEmpty()) return base

        val candidates = ArrayList<JSONObject>()
        val candDet = java.util.IdentityHashMap<JSONObject, Detection>()
        val candCropQ = java.util.IdentityHashMap<JSONObject, JSONObject>()
        val candRescue = java.util.IdentityHashMap<JSONObject, Boolean>()

        for ((d, isRescue) in evalList) {
            val pads: List<Pair<Double, Double>> = if (isRescue) {
                listOf(Pair(0.0, 0.0), Pair(0.01, 0.02))
            } else {
                listOf(Pair(cfg.d("crop.serial_pad_x", 0.12), cfg.d("crop.serial_pad_y", 0.30)))
            }
            for ((padX, padY) in pads) {
                val crop = ImageOps.paddedCrop(imgUp, d.xyxy, padX, padY, "serial").image
                val cropQ = Quality.analyzeQuality(crop, cfg)
                val cropQJson = JSONObject().put("overall", cropQ.overall).put("flags", JSONArray(cropQ.flags))
                    .put("height", crop.rows()).put("width", crop.cols())

                val variants = ArrayList<Pair<String, List<String>>>()
                variants.add(Pair("raw", emptyList()))
                if (isRescue) {
                    variants.add(Pair("gray_clahe", listOf("grayscale", "clahe:2.0")))
                } else if (cfg.b("$ocfg.crop_variants", true)) {
                    for (g in Preprocess.cropVariantOps(cropQ, cfg, "serial")) variants.add(Pair(g.flag, g.ops))
                }
                val seen = HashSet<List<String>>()
                // Preserve the calibrated primary path (its raw variant is implicit);
                // zoom-rescue boxes need raw OCR to stay correctly padded.
                if (!isRescue) seen.add(emptyList())
                for ((vname, ops) in variants) {
                    if (!seen.add(ops)) continue
                    val proc: Mat = try {
                        ImageOps.bgr3(if (ops.isNotEmpty()) Preprocess.applyOps(crop, ops) else crop)
                    } catch (_: Exception) {
                        continue
                    }
                    val applied = ArrayList<String>()
                    if (ops.isNotEmpty()) applied.addAll(ops) else applied.add("raw")
                    val (up, factor) = Preprocess.upscaleToMinSide(proc, upscaleMinH, maxUp)
                    if (factor > 1.01) applied.add("upscale:" + String.format(Locale.US, "%.2f", factor))
                    val (text, conf) = rec.recognize(up)
                    if (text.isEmpty()) {
                        if (up !== proc) up.release()
                        if (proc !== crop) proc.release()
                        continue
                    }
                    val cs = Postprocess.cleanSerial(text, minD, maxD)
                    val valid = cs.getBoolean("valid")
                    val cleanText = cs.getString("text")
                    if (isRescue && !EngineRescuePolicy.zoomSerialTextAllowed(valid, cleanText, zoomMinDigits)) {
                        if (up !== proc) up.release()
                        if (proc !== crop) proc.release()
                        continue
                    }
                    val eff = if (valid) conf * cs.getDouble("penalty") else conf * 0.4
                    val accepted = valid && eff >= minConf
                    val cand = JSONObject()
                    cand.put("raw_text", text)
                    cand.put("text", if (valid) cs.getString("text") else text)
                    cand.put("digits", cs.getString("text"))
                    cand.put("value_str", if (valid) cs.getString("text") else "")
                    cand.put(
                        "value",
                        if (accepted && cs.getString("text").isNotEmpty()) cs.getString("text").toLong() else JSONObject.NULL,
                    )
                    cand.put("conf", PyMath.round(conf, 4))
                    cand.put("effective_conf", PyMath.round(eff, 4))
                    cand.put("valid", valid)
                    cand.put("accepted", accepted)
                    cand.put("method", if (isRescue) "zoom_rescue" else "rec_only")
                    cand.put("filters", JSONArray(applied))
                    cand.put("_rescue", isRescue)
                    candDet[cand] = d
                    candCropQ[cand] = cropQJson
                    candRescue[cand] = isRescue
                    candidates.add(cand)
                    if (valid && eff >= minConf + 0.08 && (ops.isEmpty() || factor <= 1.01)) {
                        if (ops.isEmpty() || vname == "fixed") {
                            if (up !== proc) up.release()
                            if (proc !== crop) proc.release()
                            break
                        }
                    }
                    if (up !== proc) up.release()
                    if (proc !== crop) proc.release()
                }
                crop.release()
            }
        }
        if (candidates.isEmpty()) return base

        // Preserve the calibrated oracle selection: highest effective confidence,
        // never longest-string preference. Stronger zoom candidates win naturally
        // when the primary read failed; calibrated primary reads are not replaced
        // by longer guesses.
        val best: JSONObject = EngineRescuePolicy.selectSerialCandidate(candidates) ?: return base

        val chosenDet = candDet[best] ?: evalList[0].first
        val x1 = chosenDet.xyxy[0]; val y1 = chosenDet.xyxy[1]
        val x2 = chosenDet.xyxy[2]; val y2 = chosenDet.xyxy[3]
        val h = imgUp.rows(); val w = imgUp.cols()
        base.put("box", JSONArray(listOf(PyMath.round(x1, 2), PyMath.round(y1, 2), PyMath.round(x2, 2), PyMath.round(y2, 2))))
        base.put(
            "box_norm",
            JSONArray(listOf(PyMath.round(x1 / w, 6), PyMath.round(y1 / h, 6), PyMath.round(x2 / w, 6), PyMath.round(y2 / h, 6))),
        )
        base.put("det_conf", PyMath.round(chosenDet.conf.toDouble(), 4))
        base.put("box_height_px", PyMath.round(y2 - y1, 2))
        val chosenQ = candCropQ[best]
        if (chosenQ != null) base.put("crop_quality", chosenQ)
        if (chosenDet !== det) detMap["serial"] = chosenDet
        if (candRescue[best] == true) base.put("_zoom_rescue_used", true)

        // Remove internal bookkeeping keys from the candidate exposed publicly.
        val accepted = best.optBoolean("accepted", false)
        base.put("raw_text", best.getString("raw_text"))
        base.put("text", best.getString("text"))
        base.put("digits", best.getString("digits"))
        base.put("value_str", if (accepted) best.getString("value_str") else "")
        base.put("value", if (accepted && !best.isNull("value")) best.get("value") else JSONObject.NULL)
        base.put("ocr_conf", best.getDouble("conf"))
        base.put("effective_conf", best.getDouble("effective_conf"))
        base.put("method", best.getString("method"))
        base.put("filters", best.getJSONArray("filters"))
        base.put("accepted", accepted)
        base.put("valid", best.getBoolean("valid"))
        val sortedCands = candidates.sortedWith(
            compareBy<JSONObject> { !it.optBoolean("valid", false) }
                .thenByDescending { it.optDouble("effective_conf", 0.0) },
        ).take(4)
        val pub = JSONArray()
        for (c in sortedCands) pub.put(candidatePublic(c))
        base.put("candidates", pub)
        base.put("status", if (accepted) "ok" else "low_confidence")
        return base
    }
}

/**
 * Pure policy helpers for the rescue paths, kept separate so they can be unit-tested
 * without loading ONNX models or OpenCV native code.
 */
internal object EngineRescuePolicy {
    /** When TTA is not decisive, every rotation is scored by independent evidence. */
    fun rotationEvidenceCandidates(order: List<Int>): List<Int> = order.distinct()

    /** Geometry gate for low-threshold zoom serial boxes (rejects logos/watermarks/lines). */
    fun zoomSerialBoxEligible(
        boxW: Double,
        boxH: Double,
        imgW: Double,
        imgH: Double,
        minHeightFrac: Double,
        minWidthFrac: Double,
        minAspect: Double,
    ): Boolean {
        if (boxW <= 0.0 || boxH <= 0.0 || imgW <= 0.0 || imgH <= 0.0) return false
        if (boxH / imgH < minHeightFrac) return false
        if (boxW / imgW < minWidthFrac) return false
        if (boxW / maxOf(1.0, boxH) < minAspect) return false
        return true
    }

    /** Zoom-rescued serial reads must be clean and long (full barcode line). */
    fun zoomSerialTextAllowed(valid: Boolean, cleanText: String, minDigits: Int): Boolean =
        valid && cleanText.length >= minDigits

    /**
     * Serial candidate selection: accepted first, then valid, then any, choosing the
     * highest effective confidence within the winning tier. Length is never a tie-break.
     */
    fun selectSerialCandidate(candidates: List<JSONObject>): JSONObject? {
        if (candidates.isEmpty()) return null
        fun bestIn(list: List<JSONObject>): JSONObject =
            list.maxByOrNull { it.optDouble("effective_conf", 0.0) }!!
        val accepted = candidates.filter { it.optBoolean("accepted", false) }
        if (accepted.isNotEmpty()) return bestIn(accepted)
        val valid = candidates.filter { it.optBoolean("valid", false) }
        if (valid.isNotEmpty()) return bestIn(valid)
        return bestIn(candidates)
    }
}
