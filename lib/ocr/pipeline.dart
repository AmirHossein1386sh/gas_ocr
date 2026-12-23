// Pure-Dart port of the Phase-3 OCR-first pipeline (pipeline_v3.py):
// quality -> enhancement copy -> 0/180 localization + minimal crop OCR ->
// orientation selection (with full-image readability fallback) -> full-image
// OCR on selected orientation -> full band-crop recovery -> reading/serial
// resolution -> public gas-meter-ocr-3.0 response.
//
// The stored frame is never modified and ground truth never enters runtime.
import 'dart:convert';
import 'dart:math' as math;
import 'dart:typed_data';

import 'config.dart';
import 'common.dart';
import 'image_utils.dart';
import 'orientation.dart';
import 'quality.dart';
import 'recovery.dart';
import 'strip_localizer.dart';
import 'text_candidates.dart';

/// A full-image OCR box as expected by buildCandidates().
class FullOcrBox {
  FullOcrBox({
    required this.polygon,
    required this.text,
    required this.recConfidence,
    required this.detConfidence,
  });

  final List<List<double>> polygon;
  final String text;
  final double recConfidence;
  final double detConfidence;

  Map<String, dynamic> toJson() => {
        'polygon': polygon,
        'text': text,
        'recConfidence': recConfidence,
        'detConfidence': detConfidence,
      };
}

typedef FullOcrRunner = Future<List<FullOcrBox>> Function(BgrImage imageBgr);

class PipelineResult {
  PipelineResult({
    required this.publicResponse,
    required this.quality,
    required this.enhancement,
    required this.orientation,
    required this.localization,
    required this.recoverySummary,
    required this.hypotheses,
    required this.timingsMs,
    required this.sourceWidth,
    required this.sourceHeight,
    required this.selectedRotation,
    required this.configVersion,
    required this.modelName,
    required this.warningsExtra,
    required this.readingReasons,
    required this.serialReasons,
    required this.readingPolicyReasons,
    this.recoveryRecords = const [],
  });

  final Map<String, dynamic> publicResponse;
  final Map<String, dynamic> quality;
  final Map<String, dynamic> enhancement;
  final Map<String, dynamic> orientation;
  final Map<String, dynamic>? localization;
  final Map<String, dynamic> recoverySummary;
  final Map<String, dynamic> hypotheses;
  final Map<String, double> timingsMs;
  final int sourceWidth;
  final int sourceHeight;
  final int selectedRotation;
  final String configVersion;
  final String modelName;
  final List<String> warningsExtra;
  final List<String> readingReasons;
  final List<String> serialReasons;
  final List<String> readingPolicyReasons;
  final List<Map<String, dynamic>> recoveryRecords;

  String get publicJson => jsonEncode(publicResponse);

  Map<String, dynamic> get publicJsonMap => asDynMap(jsonDecode(publicJson));
}

class OcrFirstPipelineV3 {
  OcrFirstPipelineV3({
    Map<String, dynamic>? config,
    required this.fullOcr,
    required this.cropRecognizer,
    this.modelName = kOcrModelName,
  }) : cfg = config ?? defaultConfigV3();

  final Map<String, dynamic> cfg;
  final FullOcrRunner fullOcr;
  final CropRecognizer cropRecognizer;
  final String modelName;

  // Overridable for tests/diagnostics.
  Map<String, dynamic> localize(BgrImage img) => StripLocalizer.localize(img);

  Future<Map<String, dynamic>> _fullImageStateAsync(BgrImage ocrInputForRotation, int rotation,
      BgrImage originalBgr, Map<String, dynamic> plan) async {
    final cfgLocal = cfg;
    final w = originalBgr.width, h = originalBgr.height;
    final sw = Stopwatch()..start();
    final tokens = await fullOcr(ocrInputForRotation);
    final ocrMs = sw.elapsedMicroseconds / 1000.0;
    final rawBoxes = [for (final t in tokens) t.toJson()];
    final built = buildCandidates(rawBoxes, rotation, originalBgr, cfgLocal,
        provenance: {'model': modelName, 'preprocessingRoute': plan['route']});
    final dedup = removeDuplicates(built['items'] as List<Map<String, dynamic>>, cfgLocal);
    final kept = dedup.kept;
    final grouped = groupCandidates(kept, rotation, cfgLocal);
    final classified = classifyCandidates(
        grouped['candidates'] as List<Map<String, dynamic>>, [w, h], rotation, cfgLocal);
    return {
      'rotation': rotation,
      'ocr': {
        'model': modelName,
        'count': tokens.length,
        'boxes': rawBoxes,
      },
      'ocr_ms': roundN(ocrMs, 2),
      'normalization': {
        'rawCount': built['rawCount'],
        'deduplicatedCount': kept.length,
        'duplicates': dedup.duplicates,
        'items': kept,
      },
      'grouping': {
        'groupCount': grouped['groupCount'],
        'candidates': grouped['candidates'],
        'decisions': grouped['decisions'],
        'ungroupedNumericSingles': grouped['ungroupedNumericSingles'],
        'numericCount': grouped['numericCount'],
      },
      'classifiedCandidates': classified,
      'preprocessingRoute': plan['route'],
    };
  }

  Map<String, dynamic> _summarizeFullOcrForOrientation(Map<String, dynamic> state,
      Map<String, dynamic>? localization, List<int> originalSize, int rotation) {
    final classified = (state['classifiedCandidates'] as List).cast<Map<String, dynamic>>();
    final grouped = asDynMap(state['grouping']);
    final readable = [
      for (final c in classified)
        if (sstr(c['rawText']).trim().isNotEmpty) c
    ];
    final sortedReadable = [...readable]..sort((a, b) {
        final c = sstr(b['rawText']).length.compareTo(sstr(a['rawText']).length);
        if (c != 0) return c;
        return classified.indexOf(a).compareTo(classified.indexOf(b));
      });
    final topText = sortedReadable.take(10).toList();
    var weightSum = 0;
    for (final c in topText) {
      weightSum += math.min(20, sstr(c['rawText']).length);
    }
    var recConf = 0.0;
    if (weightSum > 0) {
      var acc = 0.0;
      for (final c in topText) {
        acc += dnum(c['confidence']) * math.min(20, sstr(c['rawText']).length);
      }
      recConf = acc / weightSum;
    }
    final readingRes = resolveReadingV1(classified, originalSize, rotation, cfg);
    final optionScores = [
      for (final alt in (readingRes['alternatives'] as List? ?? const [])) dnum(asDynMap(alt)['score'])
    ];
    final plausibility = optionScores.isEmpty ? 0.0 : optionScores.reduce(math.max);
    final numericCount = inum(grouped['numericCount'], 0);
    final fragmented = inum(grouped['ungroupedNumericSingles'], 0);
    final groupingConsistency = numericCount > 0 ? 1.0 - (fragmented / numericCount) : 0.0;
    final ambiguous = readingRes['status'] == kUncertain &&
        (readingRes['reasons'] as List? ?? const []).contains('AMBIGUOUS_READING_CANDIDATES');
    return {
      'recognitionConfidence': roundN(recConf, 4),
      'numericPlausibility': roundN(plausibility, 4),
      'groupingConsistency': roundN(groupingConsistency, 4),
      'localizationEvidence': localizationEvidence(localization, cfg),
      'ambiguous': ambiguous,
      'readableTokenCount': readable.length,
      'serialUsed': false,
      'source': 'full_image_ocr_readability_fallback',
    };
  }

  /// Runs the complete Stage-3 pipeline on a decoded BGR frame.
  Future<PipelineResult> processBgr(BgrImage imageBgr, {String? sourceName}) async {
    final tStart = Stopwatch()..start();
    final w = imageBgr.width, h = imageBgr.height;
    final quality = assessQuality(imageBgr, cfg);
    final plan = planEnhancement(quality, cfg);
    final BgrImage ocrInput;
    final Map<String, dynamic> enhancementApplied;
    if (plan['noEnhancement'] == true) {
      ocrInput = imageBgr;
      enhancementApplied = {
        'route': 'identity',
        'operationsApplied': <Map<String, dynamic>>[],
        'noEnhancement': true,
        'geometryChanged': false,
        'coordinateMapping': 'identity',
        'originalModified': false,
      };
    } else {
      final applied = applyEnhancement(imageBgr, plan);
      ocrInput = applied.image;
      enhancementApplied = applied.applied;
    }
    final candidateRotations = [
      for (final r in (asDynMap(cfg['orientationV3'])['candidateRotations'] as List? ?? const [0, 180]))
        inum(r)
    ];
    final rotInfo = <int, Map<String, dynamic>>{};
    var localizationMsTotal = 0.0;
    var minimalRecoveryMsTotal = 0.0;

    for (final rotation in candidateRotations) {
      final hypOriginal = rotation == 0 ? imageBgr : imageBgr.rotate180();
      final swLoc = Stopwatch()..start();
      final localization = localize(hypOriginal);
      final locMs = swLoc.elapsedMicroseconds / 1000.0;
      final swMin = Stopwatch()..start();
      final recMin = await runRecovery(
          hypOriginal, localization, rotation, [w, h], cropRecognizer, cfg,
          plan: 'minimal');
      final minRecoveryMs = swMin.elapsedMicroseconds / 1000.0;
      localizationMsTotal += locMs;
      minimalRecoveryMsTotal += minRecoveryMs;
      final summary = summarizeCropOrientation(recMin, localization, cfg);
      final score = scoreOrientationV3(summary, cfg);
      rotInfo[rotation] = {
        'rotation': rotation,
        'localization': localization,
        'localization_ms': roundN(locMs, 2),
        'recoveryMinimal': recMin,
        'minimalRecoveryMs': roundN(minRecoveryMs, 2),
        'orientationSummary': summary,
        'orientationScore': score,
        'fullImageState': null,
      };
    }

    final cropScores = {
      for (final r in candidateRotations) r: dnum(asDynMap(rotInfo[r]!['orientationScore'])['score'])
    };
    var orientationSelection = selectOrientationV3(cropScores, cfg);
    final ocfg = asDynMap(cfg['orientationV3']);
    bool weakEvidenceOne(Map<String, dynamic> info) {
      final s = asDynMap(info['orientationSummary']);
      return dnum(s['recognitionConfidence']) < 0.30 &&
          dnum(s['numericPlausibility']) < 0.40 &&
          inum(s['acceptedRecordCount']) == 0;
    }

    bool cropEvidenceWeak = rotInfo.values.every(weakEvidenceOne) ||
        (rotInfo.values.every((i) => dnum(asDynMap(i['orientationSummary'])['recognitionConfidence']) < 0.25) &&
            rotInfo.values.every((i) => dnum(asDynMap(i['orientationSummary'])['numericPlausibility']) < 0.40));
    final maxCropScore = cropScores.values.isEmpty ? 0.0 : cropScores.values.reduce(math.max);
    if (maxCropScore < dnum(ocfg['minCropScoreForDirectSelection'], 0.45)) {
      cropEvidenceWeak = true;
    }
    String? fallbackReason;
    if (cropEvidenceWeak) {
      fallbackReason = 'weak_crop_evidence';
    } else if (orientationSelection['ambiguous'] == true) {
      fallbackReason = 'orientation_score_tie';
    } else if (dnum(orientationSelection['scoreDifference']) < dnum(ocfg['fallbackMargin'], 0.08)) {
      fallbackReason = 'low_crop_score_margin';
    }
    final fallbackUsed = fallbackReason != null;
    if (fallbackUsed) {
      final fullScores = <int, double>{};
      for (final rotation in candidateRotations) {
        final hypOcr = rotation == 0 ? ocrInput : ocrInput.rotate180();
        final state = await _fullImageStateAsync(hypOcr, rotation, imageBgr, plan);
        final fullSummary = _summarizeFullOcrForOrientation(
            state, asDynMap(rotInfo[rotation]!['localization']), [w, h], rotation);
        final fullScore = scoreOrientationV3(fullSummary, cfg);
        rotInfo[rotation]!['fullImageState'] = state;
        rotInfo[rotation]!['fullOrientationSummary'] = fullSummary;
        rotInfo[rotation]!['fullOrientationScore'] = fullScore;
        fullScores[rotation] = dnum(fullScore['score']);
      }
      final fullSelection = selectOrientationV3(fullScores, cfg,
          method: 'localization_and_full_ocr_readability_fallback');
      fullSelection['fallbackReason'] = fallbackReason;
      fullSelection['fullHypothesisScores'] = {
        for (final r in candidateRotations) '$r': fullScores[r]
      };
      final keepCrop = fallbackReason == 'low_crop_score_margin' &&
          orientationSelection['ambiguous'] != true &&
          (fullSelection['ambiguous'] == true ||
              dnum(fullSelection['scoreDifference']) < dnum(orientationSelection['scoreDifference']));
      fullSelection['fallbackOverride'] = !keepCrop;
      if (keepCrop) {
        orientationSelection = Map<String, dynamic>.from(orientationSelection);
        orientationSelection['fallbackConsulted'] = true;
        orientationSelection['fallbackReason'] = fallbackReason;
        orientationSelection['fullHypothesisScores'] = {
          for (final r in candidateRotations) '$r': fullScores[r]
        };
        orientationSelection['fallbackOverride'] = false;
      } else {
        orientationSelection = fullSelection;
      }
    }
    orientationSelection['serialUsed'] = false;
    orientationSelection['cropHypothesisScores'] = {
      for (final r in candidateRotations) '$r': cropScores[r]
    };

    final selectedRotation = inum(orientationSelection['rotation']);
    final selectedInfo = rotInfo[selectedRotation]!;

    final swFull = Stopwatch()..start();
    if (selectedInfo['fullImageState'] == null) {
      final hypOcr = selectedRotation == 0 ? ocrInput : ocrInput.rotate180();
      selectedInfo['fullImageState'] =
          await _fullImageStateAsync(hypOcr, selectedRotation, imageBgr, plan);
    }
    final fullOcrMs = swFull.elapsedMicroseconds / 1000.0;
    final fullState = asDynMap(selectedInfo['fullImageState']);
    final classifiedFull = (fullState['classifiedCandidates'] as List).cast<Map<String, dynamic>>();

    final hypOriginalSelected = selectedRotation == 0 ? imageBgr : imageBgr.rotate180();
    var recoveryPlan = sstr(asDynMap(cfg['recovery'])['mode'], 'full');
    if (recoveryPlan != 'full' && recoveryPlan != 'minimal') recoveryPlan = 'full';
    final swRec = Stopwatch()..start();
    final recoveryFull = await runRecovery(
        hypOriginalSelected,
        asDynMap(selectedInfo['localization']),
        selectedRotation,
        [w, h],
        cropRecognizer,
        cfg,
        plan: recoveryPlan);
    final recoveryMs = swRec.elapsedMicroseconds / 1000.0;

    final localizationSelected = asDynMap(selectedInfo['localization']);
    final reading = resolveReadingV3(recoveryFull, classifiedFull, localizationSelected,
        selectedRotation, [w, h], cfg, orientation: orientationSelection);
    final v1Serial = resolveSerialV1(classifiedFull, reading, [w, h], selectedRotation, cfg);
    final serial = resolveSerialV3(
        classifiedFull, reading, [w, h], selectedRotation, cfg, v1Serial);

    final public = buildPublicResponse(reading, serial, orientationSelection, quality);
    // Validate with the pure-Dart public contract adapter (gas-meter-ocr-3.0).
    final decodedBack = jsonDecode(jsonEncode(public));
    validatePublicResponseMap(decodedBack);

    final totalMs = tStart.elapsedMicroseconds / 1000.0;
    final hypothesesOut = <String, dynamic>{};
    for (final rotation in candidateRotations) {
      final info = rotInfo[rotation]!;
      final entry = <String, dynamic>{
        'rotation': rotation,
        'localizationStatus': asDynMap(info['localization'])['status'],
        'localizationConfidence': asDynMap(info['localization'])['confidence'],
        'orientationSummary': info['orientationSummary'],
        'orientationScore': info['orientationScore'],
        'minimalRecoveryMs': info['minimalRecoveryMs'],
      };
      if (info['fullOrientationSummary'] != null) {
        entry['fullOrientationSummary'] = info['fullOrientationSummary'];
        entry['fullOrientationScore'] = info['fullOrientationScore'];
        entry['orientationSummary'] = {
          ...asDynMap(info['orientationSummary']),
          'fallback': {
            'used': true,
            'reason': fallbackReason,
            'fullImage': info['fullOrientationSummary'],
          },
        };
      }
      if (rotation == selectedRotation) {
        entry['fullOcrMs'] = roundN(fullOcrMs, 2);
        entry['recoveryMs'] = roundN(recoveryMs, 2);
      }
      hypothesesOut['$rotation'] = entry;
    }

    final timings = <String, double>{
      'orientation_localization_ms': roundN(localizationMsTotal, 2),
      'orientation_minimal_recovery_ms': roundN(minimalRecoveryMsTotal, 2),
      'full_ocr_ms': roundN(fullOcrMs, 2),
      'recovery_ms': roundN(recoveryMs, 2),
      'total_ms': roundN(totalMs, 2),
    };

    return PipelineResult(
      publicResponse: asDynMap(jsonDecode(jsonEncode(public))),
      quality: quality,
      enhancement: enhancementApplied,
      orientation: orientationSelection,
      localization: localizationSelected,
      recoverySummary: {
        'status': recoveryFull['status'],
        'plan': recoveryFull['plan'],
        'acceptedRecordCount': recoveryFull['acceptedRecordCount'],
        'rejectedRecordCount': recoveryFull['rejectedRecordCount'],
        'summary': recoveryFull['summary'],
        'recordCount': (recoveryFull['records'] as List).length,
        'integerGroupCount': (recoveryFull['integerGroups'] as List).length,
        'decimalGroupCount': (recoveryFull['decimalGroups'] as List).length,
        'combinedPairCount': (recoveryFull['combinedPairs'] as List).length,
      },
      hypotheses: hypothesesOut,
      timingsMs: timings,
      sourceWidth: w,
      sourceHeight: h,
      selectedRotation: selectedRotation,
      configVersion: kConfigVersionV3,
      modelName: modelName,
      warningsExtra: const [],
      readingReasons: [
        for (final r in (reading['reasons'] as List? ?? const [])) sstr(r)
      ],
      serialReasons: [
        for (final r in (serial['reasons'] as List? ?? const [])) sstr(r)
      ],
      readingPolicyReasons: [
        for (final r in (reading['policyReasons'] as List? ?? const [])) sstr(r)
      ],
      recoveryRecords: [
        for (final rec in (recoveryFull['records'] as List? ?? const []))
          {
            'variantId': asDynMap(rec)['variantId'],
            'bandRole': asDynMap(rec)['bandRole'],
            'mode': asDynMap(rec)['mode'],
            'targetHeight': asDynMap(rec)['targetHeight'],
            'rawText': asDynMap(rec)['rawText'],
            'confidence': asDynMap(rec)['confidence'],
            'accepted': asDynMap(rec)['accepted'],
            'digits': asDynMap(asDynMap(rec)['normalized'])['digits'],
            'rejectReasons': asDynMap(asDynMap(rec)['normalized'])['rejectReasons'],
            'splitSkipped': asDynMap(rec)['splitSkipped'],
          }
      ],
    );
  }

  /// Decode-then-run entrypoint. Returns an INVALID_IMAGE public response when
  /// bytes cannot be decoded.
  Future<PipelineResult> processBytes(Uint8List bytes, {String? sourceName}) async {
    final decoded = decodeImageBytesBgr(bytes);
    if (decoded == null) {
      final pub = invalidImageResponse('decode_failed');
      return PipelineResult(
        publicResponse: pub,
        quality: invalidImageAssessment('decode_failed', cfg),
        enhancement: const {},
        orientation: {'rotation': 0, 'confidence': 0.0, 'ambiguous': false},
        localization: null,
        recoverySummary: const {},
        hypotheses: const {},
        timingsMs: const {},
        sourceWidth: 0,
        sourceHeight: 0,
        selectedRotation: 0,
        configVersion: kConfigVersionV3,
        modelName: modelName,
        warningsExtra: const [],
        readingReasons: const ['DECODE_FAILED'],
        serialReasons: const ['DECODE_FAILED'],
        readingPolicyReasons: const [],
      );
    }
    return processBgr(decoded, sourceName: sourceName);
  }
}

// ---------------------------------------------------------------------------
// Public response assembly/validation (schema.py, pure Dart)
// ---------------------------------------------------------------------------

Map<String, dynamic> _field(
  String status,
  Object? value,
  List<double>? bbox,
  double confidence, {
  String? integerPart,
  String? fractionalPart,
  bool includeReadingParts = false,
}) {
  final payload = <String, dynamic>{'status': status, 'value': value};
  if (includeReadingParts) {
    payload['integerPart'] = integerPart;
    payload['fractionalPart'] = fractionalPart;
  }
  payload['boundingBox'] = bbox;
  payload['confidence'] = roundN(clip01(confidence), 4);
  return payload;
}

Map<String, dynamic> buildPublicResponse(
  Map<String, dynamic> reading,
  Map<String, dynamic> serial,
  Map<String, dynamic> orientation,
  Map<String, dynamic> quality,
) {
  final readingStatus = sstr(reading['status']);
  final serialStatus = sstr(serial['status']);
  final qStatus = sstr(quality['status']);
  String overall;
  if (qStatus == 'INVALID_IMAGE') {
    overall = 'INVALID_IMAGE';
  } else if (readingStatus == 'DETECTED') {
    overall = 'SUCCESS';
  } else if (readingStatus == 'UNCERTAIN' || serialStatus == 'DETECTED') {
    overall = 'PARTIAL';
  } else {
    overall = 'NO_RESULT';
  }
  final readingDetected = readingStatus == 'DETECTED';
  final serialDetected = serialStatus == 'DETECTED';
  final readingPayload = _field(
    readingStatus,
    readingDetected ? reading['value'] : null,
    boxFromList(reading['boundingBox']) == null ? null : boxToList(boxFromList(reading['boundingBox'])),
    dnum(reading['confidence']),
    integerPart: readingDetected && reading['integerPart'] is String
        ? reading['integerPart'] as String
        : null,
    fractionalPart: readingDetected && reading['fractionalPart'] is String
        ? reading['fractionalPart'] as String
        : null,
    includeReadingParts: true,
  );
  final serialPayload = _field(
    serialStatus,
    serialDetected ? serial['value'] : null,
    boxFromList(serial['boundingBox']) == null ? null : boxToList(boxFromList(serial['boundingBox'])),
    dnum(serial['confidence']),
  );
  return <String, dynamic>{
    'schemaVersion': kOcrFirstSchemaVersionLocal,
    'coordinateSpace': kOcrFirstCoordinateSpaceLocal,
    'status': overall,
    'orientation': {
      'rotation': inum(orientation['rotation']),
      'confidence': roundN(clip01(dnum(orientation['confidence'])), 4),
    },
    'quality': {
      'status': qStatus,
      'warnings': [
        for (final w in (quality['warnings'] as List? ?? const [])) w.toString()
      ],
    },
    'meterReading': readingPayload,
    'serialNumber': serialPayload,
  };
}

Map<String, dynamic> invalidImageResponse(String reason) => buildPublicResponse(
      {
        'status': 'NOT_FOUND',
        'value': null,
        'integerPart': null,
        'fractionalPart': null,
        'boundingBox': null,
        'confidence': 0.0,
      },
      {'status': 'NOT_FOUND', 'value': null, 'boundingBox': null, 'confidence': 0.0},
      {'rotation': 0, 'confidence': 0.0},
      {
        'status': 'INVALID_IMAGE',
        'warnings': ['decode_failed:$reason']
      },
    );

const String kOcrFirstSchemaVersionLocal = 'gas-meter-ocr-3.0';
const String kOcrFirstCoordinateSpaceLocal = 'ORIGINAL_FRAME';

const Set<String> _publicKeys = {
  'schemaVersion',
  'coordinateSpace',
  'status',
  'orientation',
  'quality',
  'meterReading',
  'serialNumber'
};
const Set<String> _readingKeys = {
  'status',
  'value',
  'integerPart',
  'fractionalPart',
  'boundingBox',
  'confidence'
};
const Set<String> _serialKeys = {'status', 'value', 'boundingBox', 'confidence'};
const Set<String> _forbiddenKeys = {
  'rawCandidates',
  'ocrItems',
  'candidates',
  'alternatives',
  'evidence',
  'features',
  'matchedRules',
  'rejectedRules',
  'text',
  'rawText',
  'normalizedText',
  'hypotheses',
  'items',
  'digitCandidates',
  'serialCandidates',
  'groups',
  'children',
};

bool _validBbox(Object? value) {
  if (value == null) return true;
  if (value is! List || value.length != 4) return false;
  for (final v in value) {
    if (v is! num || !v.isFinite) return false;
  }
  return true;
}

void _walkForbidden(Object? value, String path, List<String> errors) {
  if (value is Map) {
    for (final entry in value.entries) {
      final key = entry.key.toString();
      if (_forbiddenKeys.contains(key)) errors.add('forbidden internal key at $path.$key');
      _walkForbidden(entry.value, '$path.$key', errors);
    }
  } else if (value is List) {
    for (var i = 0; i < value.length; i++) {
      _walkForbidden(value[i], '$path[$i]', errors);
    }
  }
}

/// Validates a gas-meter-ocr-3.0 payload with the same rules as schema.py.
/// Throws [FormatException] when invalid. Returns the value for chaining.
Map<String, dynamic> validatePublicResponseMap(Object? obj) {
  final errors = <String>[];
  if (obj is! Map) {
    throw const FormatException('response must be a JSON object');
  }
  final map = asDynMap(obj);
  final keys = map.keys.toSet();
  if (!_setEquals(keys, _publicKeys)) {
    final missing = _publicKeys.difference(keys).toList()..sort();
    final extra = keys.difference(_publicKeys).toList()..sort();
    if (missing.isNotEmpty) errors.add('missing top-level keys: $missing');
    if (extra.isNotEmpty) errors.add('unexpected top-level keys: $extra');
  }
  if (map['schemaVersion'] != kOcrFirstSchemaVersionLocal) {
    errors.add('unsupported schemaVersion: ${map['schemaVersion']}');
  }
  if (map['coordinateSpace'] != kOcrFirstCoordinateSpaceLocal) {
    errors.add('coordinateSpace must be ORIGINAL_FRAME');
  }
  if (!const {'SUCCESS', 'PARTIAL', 'NO_RESULT', 'INVALID_IMAGE'}.contains(map['status'])) {
    errors.add('invalid status: ${map['status']}');
  }
  final orientation = map['orientation'];
  if (orientation is! Map || !_setEquals(orientation.keys.map((e) => e.toString()).toSet(), {'rotation', 'confidence'})) {
    errors.add('orientation must have exactly rotation and confidence');
  } else {
    final rot = orientation['rotation'];
    if (rot != 0 && rot != 180) errors.add('orientation.rotation must be 0 or 180');
    final conf = orientation['confidence'];
    if (conf is! num || conf < 0 || conf > 1) {
      errors.add('orientation.confidence must be in [0, 1]');
    }
  }
  final quality = map['quality'];
  if (quality is! Map ||
      !_setEquals(quality.keys.map((e) => e.toString()).toSet(), {'status', 'warnings'})) {
    errors.add('quality must have exactly status and warnings');
  } else {
    if (!const {'ACCEPTABLE', 'DEGRADED', 'INSUFFICIENT', 'INVALID_IMAGE'}
        .contains(quality['status'])) {
      errors.add('invalid quality.status: ${quality['status']}');
    }
    final warnings = quality['warnings'];
    if (warnings is! List || warnings.any((w) => w is! String)) {
      errors.add('quality.warnings must be a list of strings');
    }
  }
  for (final spec in [
    ('meterReading', _readingKeys),
    ('serialNumber', _serialKeys)
  ]) {
    final name = spec.$1;
    final field = map[name];
    if (field is! Map) {
      errors.add('$name must be an object');
      continue;
    }
    final fmap = asDynMap(field);
    if (!_setEquals(fmap.keys.toSet(), spec.$2)) {
      errors.add('$name keys must be exactly ${spec.$2.toList()..sort()}');
      continue;
    }
    final status = fmap['status'];
    if (!const {'DETECTED', 'UNCERTAIN', 'NOT_FOUND'}.contains(status)) {
      errors.add('$name.status invalid: $status');
      continue;
    }
    final conf = fmap['confidence'];
    if (conf is! num || conf < 0 || conf > 1) {
      errors.add('$name.confidence must be in [0, 1]');
    }
    if (!_validBbox(fmap['boundingBox'])) {
      errors.add('$name.boundingBox must be null or [x, y, width, height]');
    }
    if (status == 'DETECTED') {
      final value = fmap['value'];
      if (value is! String || value.isEmpty) {
        errors.add('$name.value must be a non-empty string when DETECTED');
      }
      if (fmap['boundingBox'] == null) {
        errors.add('$name.boundingBox is required when DETECTED');
      }
      if (name == 'meterReading') {
        final intPart = fmap['integerPart'];
        final fracPart = fmap['fractionalPart'];
        if (intPart is! String || intPart.isEmpty) {
          errors.add('meterReading.integerPart must be non-empty when DETECTED');
        }
        if (fracPart != null && fracPart is! String) {
          errors.add('meterReading.fractionalPart must be null or string');
        }
        final expected = '$intPart${fracPart is String && fracPart.isNotEmpty ? '.$fracPart' : ''}';
        if (value != expected) {
          errors.add('meterReading.value does not match integerPart/fractionalPart');
        }
      }
    } else {
      if (fmap['value'] != null) errors.add('$name.value must be null when $status');
      if (status == 'NOT_FOUND' && fmap['boundingBox'] != null) {
        errors.add('$name.boundingBox must be null when NOT_FOUND');
      }
      if (name == 'meterReading' &&
          (fmap['integerPart'] != null || fmap['fractionalPart'] != null)) {
        errors.add('meterReading parts must be null unless DETECTED');
      }
    }
  }
  if (map['status'] == 'INVALID_IMAGE' &&
      (map['quality'] is! Map || (map['quality'] as Map)['status'] != 'INVALID_IMAGE')) {
    errors.add('status INVALID_IMAGE requires quality.status INVALID_IMAGE');
  }
  _walkForbidden(map, r'$', errors);
  if (errors.isNotEmpty) {
    throw FormatException('public response validation failed: ${errors.join('; ')}');
  }
  return map;
}

bool _setEquals(Set<String> a, Set<String> b) =>
    a.length == b.length && a.every(b.contains);
