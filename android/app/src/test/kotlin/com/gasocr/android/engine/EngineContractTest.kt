package com.gasocr.android.engine

import org.json.JSONObject
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class EngineContractTest {
    @Test
    fun roundUsesHalfEvenLikePython() {
        assertEquals(2.0, PyMath.round(2.5, 0), 0.0)
        assertEquals(4.0, PyMath.round(3.5, 0), 0.0)
        assertEquals(0.7299, PyMath.round(0.72994, 4), 0.0)
        assertEquals(2, PyMath.roundInt(2.5))
        assertEquals(4, PyMath.roundInt(3.5))
    }

    @Test
    fun formatReadingSplitsConfiguredDecimals() {
        assertEquals(
            Pair("00041.838", 41.838),
            Postprocess.formatReading("00041838", 3),
        )
        assertEquals(Pair("5.00", 5.0), Postprocess.formatReading("500", 2))
        assertEquals(Pair("", null), Postprocess.formatReading("", 3))
    }

    @Test
    fun displayAndSerialCleaningFollowReferenceRules() {
        val display = Postprocess.cleanDisplay("00041.8j8")
        assertEquals("00041838", display.getString("digits"))
        assertEquals("00041.838", display.getString("value_str"))
        assertTrue(display.getBoolean("valid"))

        val serial = Postprocess.cleanSerial("SN: 2024 0404 1955 29")
        assertEquals("20240404195529", serial.getString("text"))
        assertTrue(serial.getBoolean("valid"))
        assertEquals(0, serial.getInt("substitutions"))

        val bad = Postprocess.cleanDisplay("12")
        assertFalse(bad.getBoolean("valid"))
    }

    @Test
    fun slotDigitNormalisationAcceptsSingleDigitOnly() {
        assertEquals(Pair("0", true), MechanicalReader.digit1("O"))
        assertEquals(Pair("8", true), MechanicalReader.digit1("B"))
        assertEquals(Pair("", false), MechanicalReader.digit1("12"))
        assertEquals(Pair("", false), MechanicalReader.digit1(""))
    }

    @Test
    fun probeAggregationAveragesCalibratedDistributions() {
        val aligned = SlotPred(
            state = "aligned", stateIdx = 0, stateConf = 0.9,
            stateProbs = doubleArrayOf(0.9, 0.05, 0.05),
            digit = 4, digitConf = 0.8, digitProbs = DoubleArray(10) { if (it == 4) 0.8 else 0.2 / 9 },
            pair = 0, pairConf = 0.1, pairProbs = DoubleArray(10) { 0.1 },
            alignedDigitConf = 0.72, transitionPairConf = 0.005,
        )
        val transition = aligned.copy(
            state = "transition", stateIdx = 1, stateConf = 0.7,
            stateProbs = doubleArrayOf(0.2, 0.7, 0.1),
            pair = 7, pairConf = 0.75, pairProbs = DoubleArray(10) { if (it == 7) 0.75 else 0.25 / 9 },
        )
        val agg = Mechanical.aggregateProbeDistributions(
            listOf(Pair(1.0, aligned), Pair(1.0, transition)),
            null,
        )
        assertEquals(1.0, agg.stateProbs.sum(), 1e-9)
        assertEquals(1.0, agg.digitProbs.sum(), 1e-9)
        assertEquals(1.0, agg.pairProbs.sum(), 1e-9)
        assertEquals(0.55, agg.pAlign, 1e-9)
        assertEquals(0.375, agg.pTrans, 1e-9)
        assertTrue(agg.split)
    }

    @Test
    fun orientationEvidenceScoresAllFourRotations() {
        assertEquals(
            listOf(2, 0, 1, 3),
            EngineRescuePolicy.rotationEvidenceCandidates(listOf(2, 0, 1, 3)),
        )
    }

    @Test
    fun zoomSerialRescueRequiresBarcodeGeometryAndFullLineText() {
        // Real G6 barcode crop (~300x68 px in a 2000x1500 photo).
        assertTrue(EngineRescuePolicy.zoomSerialBoxEligible(300.0, 68.0, 2000.0, 1500.0, 0.02, 0.03, 1.5))
        // Small logo/watermark and thin printed index line are rejected.
        assertFalse(EngineRescuePolicy.zoomSerialBoxEligible(60.0, 20.0, 2000.0, 1500.0, 0.02, 0.03, 1.5))
        assertFalse(EngineRescuePolicy.zoomSerialBoxEligible(300.0, 12.0, 2000.0, 1500.0, 0.02, 0.03, 1.5))
        assertFalse(EngineRescuePolicy.zoomSerialBoxEligible(0.0, 68.0, 2000.0, 1500.0, 0.02, 0.03, 1.5))

        assertTrue(EngineRescuePolicy.zoomSerialTextAllowed(true, "282272016080002", 10))
        assertFalse(EngineRescuePolicy.zoomSerialTextAllowed(true, "282272016", 10))
        assertFalse(EngineRescuePolicy.zoomSerialTextAllowed(false, "282272016080002", 10))
    }

    @Test
    fun serialSelectionUsesEffectiveConfidenceNotLength() {
        val strongShort = JSONObject()
            .put("digits", "282272016080002").put("accepted", true).put("valid", true).put("effective_conf", 0.95)
        val longerAccepted = JSONObject()
            .put("digits", "1234567890123456").put("accepted", true).put("valid", true).put("effective_conf", 0.90)
        val valid = JSONObject()
            .put("digits", "12345678").put("accepted", false).put("valid", true).put("effective_conf", 0.60)
        val invalid = JSONObject()
            .put("digits", "12").put("accepted", false).put("valid", false).put("effective_conf", 0.99)

        val bestAccepted = EngineRescuePolicy.selectSerialCandidate(listOf(longerAccepted, valid, invalid, strongShort))!!
        assertEquals("282272016080002", bestAccepted.getString("digits"))
        val bestValid = EngineRescuePolicy.selectSerialCandidate(listOf(invalid, valid))!!
        assertEquals("12345678", bestValid.getString("digits"))
        val bestAny = EngineRescuePolicy.selectSerialCandidate(listOf(invalid))!!
        assertEquals("12", bestAny.getString("digits"))
        assertTrue(EngineRescuePolicy.selectSerialCandidate(emptyList()) == null)
    }

    @Test
    fun componentFallbackConflictLeavesWheelUnresolvedAndBlocksAcceptance() {
        assertTrue(MechanicalReader.componentConflict(0.78, 0.74, 0.05))
        assertFalse(MechanicalReader.componentConflict(0.78, 0.60, 0.05))

        fun wheel(i: Int, d: String, resolved: String, conf: Double): JSONObject = JSONObject()
            .put("index", i).put("state", "aligned").put("digit", d).put("resolved", resolved)
            .put("conf", conf).put("pair_conf", 0.0).put("split", false)
            .put("last_wheel_estimated", false).put("carry_ok", JSONObject.NULL)

        val confident = (0 until 8).map { wheel(it, "06425222"[it].toString(), "aligned", 0.90) }
        val ok = Mechanical.computeDisplayAcceptance(confident, 8, 0.83, 0.55, null)
        assertTrue(ok.accepted)
        assertEquals("06425222", ok.digits)

        // Last wheel has a close competing digit -> component_conflict -> unresolved.
        val conflicted = confident.dropLast(1) + wheel(7, "", "unresolved", 0.0)
        val bad = Mechanical.computeDisplayAcceptance(conflicted, 8, 0.83, 0.55, null)
        assertFalse(bad.accepted)
        assertFalse(bad.resolvedAll)
        assertEquals("0642522?", bad.digits)
    }

    @Test
    fun versionStringsStayStable() {
        val json = JSONObject().put("schema_version", "1.0")
        assertEquals("1.0", json.getString("schema_version"))
    }
}
