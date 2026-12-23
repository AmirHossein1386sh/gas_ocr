// Port of ocr_first/orientation_v3.py: serial-free 0/180 orientation scoring
// with crop-OCR evidence and a full-image OCR readability fallback.
import 'dart:math' as math;

import 'common.dart';
import 'recovery.dart';

double localizationEvidence(Map<String, dynamic>? localization, Map<String, dynamic> cfg) {
  if (localization == null) return 0.0;
  final status = sstr(localization['status'], 'NOT_FOUND');
  final factors = asDynMap(asDynMap(cfg['orientationV3'])['localizationStatusFactors']);
  final factor = dnum(factors[status], 0.0);
  final conf = dnum(localization['confidence'], 0.0);
  return roundN(factor * conf.clamp(0.0, 1.0), 4);
}

Map<String, dynamic> summarizeCropOrientation(
    Map<String, dynamic>? recovery, Map<String, dynamic>? localization, Map<String, dynamic> cfg) {
  final rec = recovery ?? <String, dynamic>{};
  final records = (rec['records'] as List?) ?? const [];
  final accepted = [
    for (final r in records)
      if (asDynMap(r)['accepted'] == true) asDynMap(r)
  ];
  final locStatus = sstr(localization?['status'], 'NOT_FOUND');
  final locEv = localizationEvidence(localization, cfg);
  final summary = asDynMap(rec['summary']);
  var recConf = dnum(summary['meanTokenConfidence'], 0.0);
  if (accepted.isEmpty) recConf = 0.0;
  final plausibility = bestRecoveryPlausibility(recovery, cfg);
  final totalRecords = math.max(1, records.length);
  final acceptedRatio = records.isNotEmpty ? accepted.length / totalRecords : 0.0;
  final hasBands = ((rec['integerGroups'] as List?) ?? const []).isNotEmpty &&
      ((rec['decimalGroups'] as List?) ?? const []).isNotEmpty;
  final hasPair = ((rec['combinedPairs'] as List?) ?? const []).isNotEmpty;
  final bestPair = dnum(summary['bestPairScore'], 0.0);
  var grouping = 0.60 * acceptedRatio +
      0.25 * ((hasBands || hasPair) ? 1.0 : 0.0) +
      0.15 * math.min(1.0, bestPair);
  if (accepted.isEmpty) grouping = 0.0;
  final ambiguous =
      (locStatus == 'MULTIPLE_CANDIDATES' || locStatus == 'LOW_CONFIDENCE') && plausibility < 0.35;
  return {
    'recognitionConfidence': roundN(recConf.clamp(0.0, 1.0), 4),
    'numericPlausibility': roundN(plausibility.clamp(0.0, 1.0), 4),
    'groupingConsistency': roundN(grouping.clamp(0.0, 1.0), 4),
    'localizationEvidence': roundN(locEv, 4),
    'ambiguous': ambiguous,
    'readabilityTokenCount': accepted.length,
    'acceptedRecordCount': accepted.length,
    'totalRecordCount': records.length,
    'hasIntegerAndDecimal': hasBands,
    'hasCombinedPair': hasPair,
    'localizationStatus': locStatus,
    'serialUsed': false,
  };
}

Map<String, dynamic> scoreOrientationV3(Map<String, dynamic> summary, Map<String, dynamic> cfg) {
  final w = asDynMap(asDynMap(cfg['orientationV3'])['weights']);
  final rec = dnum(summary['recognitionConfidence'], 0.0);
  final plaus = dnum(summary['numericPlausibility'], 0.0);
  final grouping = dnum(summary['groupingConsistency'], 0.0);
  final loc = dnum(summary['localizationEvidence'], 0.0);
  final amb = summary['ambiguous'] == true ? 1.0 : 0.0;
  var score = dnum(w['recognitionConfidence'], 0.50) * rec +
      dnum(w['numericPlausibility'], 0.12) * plaus +
      dnum(w['groupingConsistency'], 0.13) * grouping +
      dnum(w['localizationEvidence'], 0.15) * loc -
      dnum(w['ambiguityPenalty'], 0.10) * amb;
  score = score.clamp(0.0, 1.0);
  return {
    'score': roundN(score, 4),
    'components': {
      'recognitionConfidence': roundN(rec, 4),
      'numericPlausibility': roundN(plaus, 4),
      'groupingConsistency': roundN(grouping, 4),
      'localizationEvidence': roundN(loc, 4),
      'ambiguityPenalty': amb,
    },
    'weights': Map<String, dynamic>.from(w),
    'serialUsed': false,
    'calibration': 'heuristic, not calibrated',
  };
}

Map<String, dynamic> selectOrientationV3(Map<int, double> scoresByRotation,
    Map<String, dynamic> cfg,
    {String method = 'localization_and_crop_orientation_selection'}) {
  final rotations = scoresByRotation.keys.toList()..sort();
  final scores = {for (final r in rotations) r: scoresByRotation[r]!.toDouble()};
  int bestRotation = rotations.first;
  for (final r in rotations.skip(1)) {
    // Ties prefer the lower rotation (stored orientation 0).
    if (scores[r]! > scores[bestRotation]!) bestRotation = r;
  }
  final others = rotations.where((r) => r != bestRotation).toList();
  var otherRotation = bestRotation;
  if (others.isNotEmpty) {
    otherRotation = others.first;
    for (final r in others.skip(1)) {
      if (scores[r]! > scores[otherRotation]!) otherRotation = r;
    }
  }
  var diff = others.isNotEmpty ? scores[bestRotation]! - scores[otherRotation]! : 0.0;
  final ocfg = asDynMap(cfg['orientationV3']);
  final tieMargin = dnum(ocfg['tieMargin'], 0.02);
  final ambiguous = others.isNotEmpty && diff < tieMargin;
  final marginScale = math.max(1e-6, dnum(ocfg['confidenceMarginScale'], 0.15));
  final confidence = 0.5 + 0.5 * (diff / marginScale).clamp(0.0, 1.0);
  if (ambiguous) {
    // Preserve the v1 tie contract: keep stored orientation (0) and flag ambiguous.
    final oldBest = bestRotation;
    bestRotation = rotations.reduce(math.min);
    otherRotation = oldBest;
    diff = scores[bestRotation]! - scores[otherRotation]!;
  }
  return {
    'rotation': bestRotation,
    'confidence': roundN(confidence, 4),
    'confidenceType': 'heuristic_from_score_margin_not_calibrated',
    'ambiguous': ambiguous,
    'scoreDifference': roundN(diff, 4),
    'hypothesisScores': {
      for (final r in rotations) '$r': scores[r],
    },
    'alternativeHypothesis': {
      'rotation': otherRotation,
      'score': scores[otherRotation] ?? 0.0,
    },
    'method': method,
    'tieMargin': tieMargin,
    'serialUsed': false,
  };
}
