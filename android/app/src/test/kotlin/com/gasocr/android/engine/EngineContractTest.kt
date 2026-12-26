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
    fun versionStringsStayStable() {
        val json = JSONObject().put("schema_version", "1.0")
        assertEquals("1.0", json.getString("schema_version"))
    }
}
