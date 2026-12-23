// Standalone E2E harness entrypoint (not used by the app UI).
// Reads E2E_IMAGES (directory) or E2E_IMAGE (single file) and writes JSON
// results to E2E_OUT. Built/run locally on Linux desktop with real ONNX OCR.
import 'dart:convert';
import 'dart:io';

import 'package:flutter/widgets.dart';

import 'ocr/image_utils.dart';
import 'ocr/pipeline.dart';
import 'ocr/ppocr.dart';

Future<void> main() async {
  WidgetsFlutterBinding.ensureInitialized();
  final outPath = Platform.environment['E2E_OUT'] ?? '/tmp/opencode/dart_v3_results.json';
  final single = Platform.environment['E2E_IMAGE'];
  final dirPath = Platform.environment['E2E_IMAGES'];
  final List<File> files;
  if (single != null && single.isNotEmpty) {
    files = [File(single)];
  } else if (dirPath != null && dirPath.isNotEmpty) {
    final all = Directory(dirPath)
        .listSync()
        .whereType<File>()
        .where((f) => RegExp(r'\.(jpe?g|png)$', caseSensitive: false).hasMatch(f.path))
        .toList()
      ..sort((a, b) => a.path.compareTo(b.path));
    final only = Platform.environment['E2E_ONLY'];
    if (only != null && only.isNotEmpty) {
      final wanted = only.split(',').map((e) => e.trim()).where((e) => e.isNotEmpty).toList();
      files = all.where((f) => wanted.any((w) => f.uri.pathSegments.last.contains(w))).toList();
    } else {
      files = all;
    }
  } else {
    stdout.writeln('E2E_HARNESS: set E2E_IMAGE or E2E_IMAGES');
    exit(2);
  }

  final swLoad = Stopwatch()..start();
  final engine = await PpOcrEngine.load();
  final loadMs = swLoad.elapsedMilliseconds;
  stdout.writeln('E2E_HARNESS loaded engine in ${loadMs}ms');
  final pipeline = OcrFirstPipelineV3(
    fullOcr: (BgrImage img) async {
      final tokens = await engine.detectAndRecognize(img);
      return [
        for (final t in tokens)
          FullOcrBox(
            polygon: [
              [t.box.x0, t.box.y0],
              [t.box.x1, t.box.y0],
              [t.box.x1, t.box.y1],
              [t.box.x0, t.box.y1],
            ],
            text: t.text,
            recConfidence: t.confidence,
            detConfidence: t.detConfidence,
          )
      ];
    },
    cropRecognizer: (crop) => engine.recognizeCrop(crop),
  );

  final results = <String, dynamic>{};
  for (final f in files) {
    final name = f.uri.pathSegments.last;
    final sw = Stopwatch()..start();
    try {
      final bytes = await f.readAsBytes();
      final r = await pipeline.processBytes(bytes, sourceName: name);
      results[name] = {
        'pub': r.publicResponse,
        'rot': r.selectedRotation,
        'qualityStatus': r.quality['status'],
        'qualityWarnings': r.quality['warnings'],
        'orientation': {
          'rotation': r.orientation['rotation'],
          'confidence': r.orientation['confidence'],
          'ambiguous': r.orientation['ambiguous'],
          'scoreDifference': r.orientation['scoreDifference'],
          'cropHypothesisScores': r.orientation['cropHypothesisScores'],
          'fullHypothesisScores': r.orientation['fullHypothesisScores'],
          'method': r.orientation['method'],
          'fallbackReason': r.orientation['fallbackReason'],
        },
        'localization': {
          'status': r.localization?['status'],
          'confidence': r.localization?['confidence'],
          'selected': r.localization?['selected'] == null
              ? null
              : {
                  'bbox': asMap(r.localization!['selected'])['bbox'],
                  'redBand': asMap(r.localization!['selected'])['redBand'],
                  'darkBand': asMap(r.localization!['selected'])['darkBand'],
                  'score': asMap(r.localization!['selected'])['score'],
                  'side': asMap(r.localization!['selected'])['side'],
                },
          'candidateCount': r.localization?['candidateCount'],
        },
        'recoverySummary': r.recoverySummary,
        'records': r.recoveryRecords,
        'timingsMs': r.timingsMs,
        'wallMs': sw.elapsedMilliseconds,
        'readingReasons': r.readingReasons,
        'serialReasons': r.serialReasons,
        'readingPolicyReasons': r.readingPolicyReasons,
      };
      stdout.writeln(
          'E2E_RESULT $name status=${r.publicResponse['status']} rot=${r.selectedRotation} '
          'reading=${r.publicResponse['meterReading']['status']}:${r.publicResponse['meterReading']['value']} '
          'serial=${r.publicResponse['serialNumber']['status']}:${r.publicResponse['serialNumber']['value']} '
          'wallMs=${sw.elapsedMilliseconds}');
    } catch (e, st) {
      results[name] = {'error': '$e', 'stack': '$st'};
      stdout.writeln('E2E_ERROR $name $e\n$st');
    }
  }
  File(outPath).writeAsStringSync(const JsonEncoder.withIndent(' ').convert(results));
  stdout.writeln('E2E_DONE wrote $outPath');
  exit(0);
}

Map<String, dynamic> asMap(Object? v) =>
    v is Map ? v.map((k, val) => MapEntry(k.toString(), val)) : <String, dynamic>{};
