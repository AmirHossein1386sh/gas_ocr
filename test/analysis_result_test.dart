import 'package:flutter_test/flutter_test.dart';
import 'package:gas_ocr_android/models/analysis_result.dart';

import 'support/sample_result.dart';

void main() {
  test('AnalysisResult parses the engine JSON contract', () {
    final result = AnalysisResult.fromJson(sampleEngineJson());

    expect(result.status, 'ok');
    expect(result.action, 'accept');
    expect(result.messageCode, 'accept');
    expect(result.isAccepted, isTrue);
    expect(result.displayValue, '00041.838');
    expect(result.displayDigits, '00041838');
    expect(result.displayMethod, 'mechanical_slots');
    expect(result.displayConfidence, closeTo(0.9511, 1e-9));
    expect(result.serialValue, '20240404195529');
    expect(result.serialConfidence, closeTo(0.8542, 1e-9));
    expect(result.inferenceConfidence, closeTo(0.9511, 1e-9));
    expect(result.warnings, isEmpty);
    expect(result.totalMs, closeTo(775.2, 1e-9));
    expect(result.prettyJson, contains('"value_str": "00041.838"'));
  });

  test('AnalysisResult tolerates missing optional sections', () {
    final result = AnalysisResult.fromJson(<String, dynamic>{
      'status': 'error',
      'action': 'retry',
      'message_code': 'no_display',
      'warnings': <String>['blur'],
    });

    expect(result.isAccepted, isFalse);
    expect(result.displayValue, isEmpty);
    expect(result.serialValue, isEmpty);
    expect(result.displayConfidence, isNull);
    expect(result.totalMs, isNull);
    expect(result.warnings, <String>['blur']);
  });
}
