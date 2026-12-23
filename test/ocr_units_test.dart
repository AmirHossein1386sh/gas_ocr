import 'dart:convert';

import 'package:flutter_test/flutter_test.dart';

import 'package:gas_meter_ocr_e2e/ocr/config.dart';
import 'package:gas_meter_ocr_e2e/ocr/orientation.dart';
import 'package:gas_meter_ocr_e2e/ocr/pipeline.dart';
import 'package:gas_meter_ocr_e2e/ocr/recovery.dart';
import 'package:gas_meter_ocr_e2e/ocr/text_candidates.dart';
import 'package:gas_meter_ocr_e2e/ocr_first_adapter.dart';

void main() {
  final cfg = defaultConfigV3();

  group('text normalization', () {
    test('foldUnicode maps full-width and Arabic-Indic digits', () {
      expect(foldUnicode('０１２３４５６７８９'), '0123456789');
      expect(foldUnicode('٠١٢٣٤٥٦٧٨٩'), '0123456789');
      expect(foldUnicode('۰۱۲۳۴۵۶۷۸۹'), '0123456789');
    });

    test('normalizeCropText accepts an 8-digit combined band', () {
      final r = normalizeCropText('CC18096-2-', 'combinedNarrow', cfg);
      expect(r['digits'], '00180962');
      expect(r['rejectReasons'], isEmpty);
    });

    test('normalizeCropText rejects an empty integer band', () {
      final r = normalizeCropText('--', 'integer', cfg);
      expect(r['digits'], '');
      expect((r['rejectReasons'] as List), isNotEmpty);
    });

    test('normalizeCropText strips punctuation on a decimal band', () {
      final r = normalizeCropText('9 6-2§-', 'decimal', cfg);
      expect(r['digits'], '962');
    });
  });

  group('combined digit split', () {
    test('standard 5 integer + 3 decimal split is certain', () {
      final s = splitCombinedDigits('00180962', 0.36, cfg);
      expect(s['ok'], isTrue);
      expect(s['method'], 'standard_layout_split');
      expect(s['integerText'], '00180');
      expect(s['fractionalText'], '962');
      expect(s['uncertain'], isFalse);
    });

    test('non-standard digit count uses width ratio and is uncertain', () {
      final s = splitCombinedDigits('12345', 0.4, cfg);
      expect(s['ok'], isTrue);
      expect(s['method'], 'band_width_ratio_split');
      expect(s['uncertain'], isTrue);
      expect((s['integerText'] as String).length + (s['fractionalText'] as String).length, 5);
    });

    test('fewer than 2 digits cannot split', () {
      expect(splitCombinedDigits('7', 0.4, cfg)['ok'], isFalse);
    });
  });

  group('serial validation', () {
    test('exact 14 digits pass', () {
      final s = normalizeSerialValue('20210603597376', cfg);
      expect(s['ok'], isTrue);
      expect(s['value'], '20210603597376');
    });

    test('leading label noise is stripped before 14 digits', () {
      final s = normalizeSerialValue('SN20210603597376', cfg);
      expect(s['ok'], isTrue);
      expect(s['value'], '20210603597376');
      expect(s['prefixStripped'], isTrue);
    });

    test('13 or 15 digits fail validation (no fabrication)', () {
      expect(normalizeSerialValue('2021060359737', cfg)['ok'], isFalse);
      expect(normalizeSerialValue('202106035973760', cfg)['ok'], isFalse);
      expect(normalizeSerialValue('', cfg)['ok'], isFalse);
    });
  });

  group('orientation selection', () {
    test('clear winner 180 wins with positive difference', () {
      final s = selectOrientationV3({0: 0.40, 180: 0.80}, cfg);
      expect(s['rotation'], 180);
      expect(s['ambiguous'], isFalse);
      expect(s['scoreDifference'], closeTo(0.40, 1e-6));
      expect(s['serialUsed'], isFalse);
    });

    test('near tie is ambiguous and keeps stored orientation 0', () {
      final s = selectOrientationV3({0: 0.500, 180: 0.505}, cfg);
      expect(s['ambiguous'], isTrue);
      expect(s['rotation'], 0);
    });

    test('exact tie stays at 0', () {
      final s = selectOrientationV3({0: 0.6, 180: 0.6}, cfg);
      expect(s['ambiguous'], isTrue);
      expect(s['rotation'], 0);
      expect(s['scoreDifference'], 0.0);
    });

    test('scores are clamped and serial is never used', () {
      final summary = summarizeCropOrientation({
        'records': const [],
        'integerGroups': const [],
        'decimalGroups': const [],
        'combinedPairs': const [],
        'summary': const {},
      }, null, cfg);
      expect(summary['serialUsed'], isFalse);
      expect(summary['recognitionConfidence'], 0.0);
      final score = scoreOrientationV3(summary, cfg);
      expect(score['score'], inInclusiveRange(0.0, 1.0));
      expect(score['serialUsed'], isFalse);
    });
  });

  group('public gas-meter-ocr-3.0 contract', () {
    Map<String, dynamic> readingDetected() => {
          'status': 'DETECTED',
          'value': '01000.001',
          'integerPart': '01000',
          'fractionalPart': '001',
          'boundingBox': [10.0, 20.0, 30.0, 40.0],
          'confidence': 0.9,
        };
    Map<String, dynamic> serialDetected() => {
          'status': 'DETECTED',
          'value': '20210603597376',
          'boundingBox': [1.0, 2.0, 3.0, 4.0],
          'confidence': 0.8,
        };
    Map<String, dynamic> notFound() => {
          'status': 'NOT_FOUND',
          'value': null,
          'integerPart': null,
          'fractionalPart': null,
          'boundingBox': null,
          'confidence': 0.0,
        };
    final orientation = {'rotation': 0, 'confidence': 1.0};
    final quality = {
      'status': 'ACCEPTABLE',
      'warnings': <String>[]
    };

    test('reading DETECTED yields SUCCESS and exact top-level keys', () {
      final pub = buildPublicResponse(readingDetected(), serialDetected(), orientation, quality);
      final parsed = OcrFirstResponse.parse(jsonEncode(pub));
      expect(parsed.status, 'SUCCESS');
      expect(parsed.meterReading.value, '01000.001');
      expect(pub.keys.toSet(), {
        'schemaVersion',
        'coordinateSpace',
        'status',
        'orientation',
        'quality',
        'meterReading',
        'serialNumber'
      });
      expect(pub['schemaVersion'], 'gas-meter-ocr-3.0');
      expect(pub['coordinateSpace'], 'ORIGINAL_FRAME');
    });

    test('reading UNCERTAIN or serial DETECTED yields PARTIAL', () {
      final uncertainReading = {
        'status': 'UNCERTAIN',
        'value': null,
        'integerPart': null,
        'fractionalPart': null,
        'boundingBox': null,
        'confidence': 0.4,
      };
      final a = buildPublicResponse(uncertainReading, serialDetected(), orientation, quality);
      expect(a['status'], 'PARTIAL');
      final b = buildPublicResponse(
          {...notFound(), 'status': 'UNCERTAIN', 'confidence': 0.2},
          serialDetected(),
          orientation,
          quality);
      expect(b['status'], 'PARTIAL');
    });

    test('nothing detected yields NO_RESULT with null values', () {
      final pub = buildPublicResponse(notFound(), {...notFound()}, orientation, quality);
      expect(pub['status'], 'NO_RESULT');
      expect(pub['meterReading']['value'], isNull);
      expect(pub['meterReading']['boundingBox'], isNull);
      expect(pub['serialNumber']['value'], isNull);
    });

    test('INVALID_IMAGE quality forces INVALID_IMAGE overall', () {
      final pub = buildPublicResponse(notFound(), {...notFound()}, orientation,
          {'status': 'INVALID_IMAGE', 'warnings': ['decode_failed:x']});
      expect(pub['status'], 'INVALID_IMAGE');
    });

    test('validator rejects forbidden internal keys and bad reading parts', () {
      final pub = buildPublicResponse(readingDetected(), serialDetected(), orientation, quality);
      final leaked = {...pub, 'debugCandidates': []};
      expect(() => validatePublicResponseMap(leaked), throwsFormatException);

      final bad = Map<String, dynamic>.from(pub);
      bad['meterReading'] = {...readingDetected(), 'fractionalPart': '999'};
      expect(() => validatePublicResponseMap(bad), throwsFormatException);

      final badRot = {...pub, 'orientation': {'rotation': 90, 'confidence': 1.0}};
      expect(() => validatePublicResponseMap(badRot), throwsFormatException);
    });
  });
}
