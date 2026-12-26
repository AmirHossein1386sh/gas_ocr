package com.gasocr.android.engine

import org.json.JSONArray
import org.json.JSONObject

/** Port of mechanical.py: pure slot-CNN aggregation/transition/carry/acceptance rules. */
object Mechanical {
    val RESOLVED_KINDS = setOf("aligned", "lower", "estimated_zero")

    data class Agg(
        val stateProbs: DoubleArray,
        val digitProbs: DoubleArray,
        val pairProbs: DoubleArray,
        val pAlign: Double,
        val pTrans: Double,
        val pUnread: Double,
        val split: Boolean,
        val aVotes: Double,
        val tVotes: Double,
        val totalW: Double,
    )

    fun aggregateProbeDistributions(probes: List<Pair<Double, SlotPred>>, cfg: EngineConfig?): Agg {
        val splitShare = cfg?.d("ocr.display.mechanical.transition.split_share_min", 0.25) ?: 0.25
        val splitProbeConf = cfg?.d("ocr.display.mechanical.transition.split_probe_conf", 0.65) ?: 0.65
        val splitVoteShare = cfg?.d("ocr.display.mechanical.transition.split_vote_share_min", 0.20) ?: 0.20
        var totalW = 0.0
        for ((wt, _) in probes) totalW += maxOf(0.0, wt)
        if (totalW <= 1e-12) {
            return Agg(
                doubleArrayOf(0.0, 0.0, 1.0), DoubleArray(10) { 0.1 }, DoubleArray(10) { 0.1 },
                0.0, 0.0, 1.0, false, 0.0, 0.0, 0.0,
            )
        }
        val st = DoubleArray(3)
        val allDp = DoubleArray(10)
        val allPp = DoubleArray(10)
        var aw = 0.0
        var tw = 0.0
        var aVotes = 0.0
        var tVotes = 0.0
        for ((wtRaw, pr) in probes) {
            val wt = maxOf(0.0, wtRaw)
            val sp = pr.stateProbs
            for (i in 0 until 3) st[i] += wt * sp[i]
            aw += wt * sp[0]
            tw += wt * sp[1]
            for (i in 0 until 10) {
                allDp[i] += wt * sp[0] * pr.digitProbs[i]
                allPp[i] += wt * sp[1] * pr.pairProbs[i]
            }
            val idx = pr.stateIdx
            val conf = pr.stateConf
            if (idx == 0 && conf >= splitProbeConf) aVotes += wt
            if (idx == 1 && conf >= splitProbeConf) tVotes += wt
        }
        for (i in 0 until 3) st[i] /= totalW
        val dprobs = if (aw > 1e-12) {
            DoubleArray(10) { allDp[it] / aw }
        } else DoubleArray(10) { 0.1 }
        val pprobs = if (tw > 1e-12) {
            DoubleArray(10) { allPp[it] / tw }
        } else DoubleArray(10) { 0.1 }
        val dSum = dprobs.sum()
        val pSum = pprobs.sum()
        for (i in 0 until 10) {
            dprobs[i] /= maxOf(1e-12, dSum)
            pprobs[i] /= maxOf(1e-12, pSum)
        }
        val pAlign = st[0]
        val pTrans = st[1]
        val pUnread = st[2]
        val split = (pAlign >= splitShare && pTrans >= splitShare) ||
            (aVotes > 0 && tVotes > 0 && minOf(aVotes, tVotes) / maxOf(1e-12, totalW) >= splitVoteShare)
        return Agg(st, dprobs, pprobs, pAlign, pTrans, pUnread, split, aVotes, tVotes, totalW)
    }

    fun emptyWheel(i: Int, reason: String = "no_crop"): JSONObject {
        val w = JSONObject()
        w.put("index", i)
        w.put("state", "unreadable")
        w.put("digit", "")
        w.put("resolved", "unresolved")
        w.put("conf", 0.0)
        w.put("state_conf", 0.0)
        w.put("digit_conf", 0.0)
        w.put("pair_conf", 0.0)
        w.put("lower", JSONObject.NULL)
        w.put("upper", JSONObject.NULL)
        w.put("pair", JSONObject.NULL)
        w.put("carry_ok", JSONObject.NULL)
        w.put("last_wheel_estimated", false)
        w.put("split", false)
        w.put("realigned", JSONObject.NULL)
        w.put("reason", reason)
        w.put("ocr_digit", "")
        w.put("ocr_conf", 0.0)
        w.put("ocr_verified", "none")
        w.put("probes", 0)
        w.put("state_probs", JSONArray(listOf(0.0, 0.0, 1.0)))
        return w
    }

    private fun argmax10(a: DoubleArray): Int {
        var k = 0
        for (i in 1 until a.size) if (a[i] > a[k]) k = i
        return k
    }

    fun decideWheel(index: Int, agg: Agg, nSlots: Int, cfg: EngineConfig?, probes: Int = 0): JSONObject {
        val alignStateMin = cfg?.d("ocr.display.mechanical.transition.align_state_min", 0.55) ?: 0.55
        val alignDigitMin = cfg?.d("ocr.display.mechanical.transition.align_digit_min", 0.40) ?: 0.40
        val transStateMin = cfg?.d("ocr.display.mechanical.transition.trans_state_min", 0.55) ?: 0.55
        val pairMin = cfg?.d("ocr.display.mechanical.transition.pair_min", 0.60) ?: 0.60
        val unreadableStateMin = cfg?.d("ocr.display.mechanical.transition.unreadable_state_min", 0.55) ?: 0.55
        val lastUnreadableAsZero = cfg?.b("ocr.display.mechanical.transition.last_unreadable_as_zero", true) ?: true
        val pAlign = agg.pAlign
        val pTrans = agg.pTrans
        val pUnread = agg.pUnread
        val split = agg.split
        val wheel = JSONObject()
        wheel.put("index", index)
        wheel.put("state", "uncertain")
        wheel.put("digit", "")
        wheel.put("resolved", "unresolved")
        wheel.put("conf", 0.0)
        wheel.put("state_conf", 0.0)
        wheel.put("digit_conf", 0.0)
        wheel.put("pair_conf", 0.0)
        wheel.put("lower", JSONObject.NULL)
        wheel.put("upper", JSONObject.NULL)
        wheel.put("pair", JSONObject.NULL)
        wheel.put("carry_ok", JSONObject.NULL)
        wheel.put("last_wheel_estimated", false)
        wheel.put("split", split)
        wheel.put("realigned", JSONObject.NULL)
        wheel.put("reason", if (split) "split" else "uncertain")
        wheel.put("probes", probes)
        wheel.put("state_probs", JSONArray(agg.stateProbs.map { PyMath.round(it, 4) }))
        if (split) return wheel
        if (pAlign >= alignStateMin && pAlign >= pTrans && pAlign >= pUnread) {
            val digit = argmax10(agg.digitProbs)
            val digitConf = agg.digitProbs[digit]
            wheel.put("state", "aligned")
            wheel.put("state_conf", PyMath.round(pAlign, 4))
            wheel.put("digit_conf", PyMath.round(digitConf, 4))
            if (digitConf >= alignDigitMin) {
                wheel.put("digit", digit.toString())
                wheel.put("resolved", "aligned")
                wheel.put("conf", PyMath.round(pAlign * digitConf, 4))
                wheel.put("reason", "avg_aligned")
            } else {
                wheel.put("reason", "digit_low")
            }
        } else if (pTrans >= transStateMin && pTrans >= pAlign && pTrans >= pUnread) {
            val lower = argmax10(agg.pairProbs)
            val pairConf = agg.pairProbs[lower]
            val upper = (lower + 1) % 10
            wheel.put("state", "transition")
            wheel.put("state_conf", PyMath.round(pTrans, 4))
            wheel.put("pair_conf", PyMath.round(pairConf, 4))
            wheel.put("lower", lower)
            wheel.put("upper", upper)
            wheel.put("pair", "$lower->$upper")
            if (pairConf >= pairMin) {
                wheel.put("digit", lower.toString())
                wheel.put("resolved", "lower")
                wheel.put("conf", PyMath.round(pTrans * pairConf, 4))
                wheel.put("reason", "transition_lower")
            } else {
                wheel.put("reason", "pair_low")
            }
        } else if (pUnread >= unreadableStateMin && pUnread >= pAlign && pUnread >= pTrans) {
            wheel.put("state", "unreadable")
            wheel.put("state_conf", PyMath.round(pUnread, 4))
            wheel.put("reason", "unreadable")
            if (index == nSlots - 1 && lastUnreadableAsZero) {
                wheel.put("digit", "0")
                wheel.put("resolved", "estimated_zero")
                wheel.put("conf", PyMath.round(pUnread, 4))
                wheel.put("last_wheel_estimated", true)
                wheel.put("reason", "last_wheel_unreadable_zero")
            }
        } else {
            wheel.put("reason", "state_low")
        }
        return wheel
    }

    fun applyCarryConstraint(wheels: List<JSONObject>, nSlots: Int? = null): Boolean {
        val n = nSlots ?: wheels.size
        var allOk = true
        for (i in 0 until maxOf(0, n - 1)) {
            val wi = wheels[i]
            if (wi.optString("resolved") != "lower") continue
            var oldAll9 = true
            var newAll0 = true
            for (j in i + 1 until n) {
                val wj = wheels[j]
                val rj = wj.optString("resolved")
                val old: Int
                val new: Int
                when (rj) {
                    "aligned" -> {
                        val d = wj.optString("digit").toIntOrNull() ?: -1
                        old = d; new = d
                    }
                    "lower" -> {
                        old = wj.optInt("lower", -1)
                        new = wj.optInt("upper", -1)
                    }
                    "estimated_zero" -> {
                        old = 0; new = 0
                    }
                    else -> {
                        old = -1; new = -1
                    }
                }
                oldAll9 = oldAll9 && old == 9
                newAll0 = newAll0 && new == 0
            }
            val ok = oldAll9 || newAll0
            wi.put("carry_ok", ok)
            if (!ok) {
                allOk = false
                wi.put("resolved", "unresolved")
                wi.put("digit", "")
                wi.put("conf", 0.0)
                wi.put("reason", "carry_mismatch")
            }
        }
        return allOk
    }

    data class Acceptance(
        val digits: String,
        val resolvedAll: Boolean,
        val validCount: Int,
        val meanConf: Double,
        val minConf: Double,
        val score: Double,
        val accepted: Boolean,
        val lastWheelEstimated: Boolean,
        val carryOk: Boolean,
        val split: Boolean,
        val transitionSlots: Int,
        val pairOk: Boolean,
    )

    fun computeDisplayAcceptance(
        wheels: List<JSONObject>, nSlots: Int, acceptMean: Double, acceptMin: Double, cfg: EngineConfig?,
    ): Acceptance {
        val pairMin = cfg?.d("ocr.display.mechanical.transition.pair_min", 0.60) ?: 0.60
        val transStateMin = cfg?.d("ocr.display.mechanical.transition.trans_state_min", 0.55) ?: 0.55
        fun resolved(w: JSONObject): String? {
            val v = w.opt("resolved")
            return if (v is String) v else null
        }
        val resolvedAll = wheels.all { resolved(it) in RESOLVED_KINDS }
        val sb = StringBuilder()
        for (w in wheels) {
            val r = resolved(w)
            if (r in RESOLVED_KINDS) sb.append(w.optString("digit")) else sb.append("?")
        }
        val digits = sb.toString()
        val confs = DoubleArray(wheels.size) { (wheels[it].opt("conf") as? Number)?.toDouble() ?: 0.0 }
        val meanConf = if (confs.isNotEmpty()) confs.average() else 0.0
        val minConf = if (confs.isNotEmpty()) confs.min() else 0.0
        val validCount = wheels.count { resolved(it) in RESOLVED_KINDS }
        val transitionSlots = wheels.count { resolved(it) == "lower" }
        val pairOk = wheels.all { w ->
            resolved(w) != "lower" ||
                (((w.opt("pair_conf") as? Number)?.toDouble() ?: 0.0) >= pairMin &&
                    ((w.opt("state_conf") as? Number)?.toDouble() ?: 0.0) >= transStateMin)
        }
        val anySplit = wheels.any { it.optBoolean("split", false) }
        val lastEst = nSlots > 0 && wheels.isNotEmpty() && wheels[nSlots - 1].optBoolean("last_wheel_estimated", false)
        val lastResolved = nSlots > 0 && wheels.size == nSlots && resolved(wheels[nSlots - 1]) in RESOLVED_KINDS
        val allCarryOk = wheels.none { w ->
            val v = w.opt("carry_ok")
            v is Boolean && !v
        }
        val accepted = resolvedAll && wheels.size == nSlots && lastResolved &&
            digits.length == nSlots && digits.all { it.isDigit() } && !anySplit && pairOk && allCarryOk &&
            meanConf >= acceptMean && minConf >= acceptMin
        return Acceptance(
            digits, resolvedAll, validCount, meanConf, minConf,
            meanConf + 0.5 * minConf, accepted, lastEst, allCarryOk, anySplit, transitionSlots, pairOk,
        )
    }

    fun wheelPublic(w: JSONObject): JSONObject {
        val keep = listOf(
            "index", "state", "digit", "resolved", "conf", "state_conf", "digit_conf", "pair_conf",
            "lower", "upper", "pair", "carry_ok", "last_wheel_estimated", "split", "realigned",
            "reason", "ocr_digit", "ocr_conf", "ocr_verified", "probes", "state_probs",
        )
        val o = JSONObject()
        for (k in keep) if (w.has(k)) o.put(k, w.get(k))
        return o
    }
}
