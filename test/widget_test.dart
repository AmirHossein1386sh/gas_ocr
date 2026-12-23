import 'dart:async';
import 'dart:convert';
import 'dart:io';
import 'dart:typed_data';

import 'package:flutter/material.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:image_picker/image_picker.dart';

import 'package:gas_meter_ocr_e2e/main.dart';
import 'package:gas_meter_ocr_e2e/ocr/config.dart';
import 'package:gas_meter_ocr_e2e/ocr/pipeline.dart';
import 'package:gas_meter_ocr_e2e/ocr_first_adapter.dart';

// 1x1 transparent PNG used only as a preview fixture.
final Uint8List kTinyPng = base64Decode(
    'iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII=');

/// The test surface is small (800x600); give the whole result column room so
/// values are on-stage without needing to scroll.
void useTallViewport(WidgetTester tester) {
  tester.view.physicalSize = const Size(900, 2200);
  tester.view.devicePixelRatio = 1.0;
  addTearDown(tester.view.reset);
}

PipelineResult buildResult({
  String overall = 'SUCCESS',
  String readingStatus = 'DETECTED',
  String? readingValue = '01000.001',
  String? integerPart = '01000',
  String? fractionalPart = '001',
  double readingConfidence = 1.0,
  List<double>? readingBox = const [10, 10, 60, 20],
  String serialStatus = 'DETECTED',
  String? serialValue = '20210603597376',
  double serialConfidence = 1.0,
  List<double>? serialBox = const [10, 40, 60, 12],
  String qualityStatus = 'ACCEPTABLE',
  List<String> warnings = const [],
  int rotation = 0,
  double orientationConfidence = 1.0,
}) {
  final public = <String, dynamic>{
    'schemaVersion': 'gas-meter-ocr-3.0',
    'coordinateSpace': 'ORIGINAL_FRAME',
    'status': overall,
    'orientation': {'rotation': rotation, 'confidence': orientationConfidence},
    'quality': {'status': qualityStatus, 'warnings': warnings},
    'meterReading': {
      'status': readingStatus,
      'value': readingStatus == 'DETECTED' ? readingValue : null,
      'integerPart': readingStatus == 'DETECTED' ? integerPart : null,
      'fractionalPart': readingStatus == 'DETECTED' ? fractionalPart : null,
      'boundingBox': readingBox,
      'confidence': readingConfidence,
    },
    'serialNumber': {
      'status': serialStatus,
      'value': serialStatus == 'DETECTED' ? serialValue : null,
      'boundingBox': serialBox,
      'confidence': serialConfidence,
    },
  };
  return PipelineResult(
    publicResponse: jsonDecode(jsonEncode(public)) as Map<String, dynamic>,
    quality: {'status': qualityStatus, 'warnings': warnings},
    enhancement: const {},
    orientation: {'rotation': rotation, 'confidence': orientationConfidence},
    localization: null,
    recoverySummary: const {},
    hypotheses: const {},
    timingsMs: const {'total_ms': 1234.0},
    sourceWidth: 100,
    sourceHeight: 80,
    selectedRotation: rotation,
    configVersion: kConfigVersionV3,
    modelName: kOcrModelName,
    warningsExtra: const [],
    readingReasons: const ['RANKED_TOP_RECOVERY_PAIR_WITH_CLEAR_MARGIN'],
    serialReasons: const ['VALIDATED_14_DIGIT_SERIAL_PATTERN'],
    readingPolicyReasons: const [],
  );
}

void main() {
  testWidgets('empty state shows pick actions', (tester) async {
    useTallViewport(tester);
    await tester.pumpWidget(GasMeterOcrApp(
      runner: (bytes, name) async => buildResult(),
      imagePicker: (source) async => null,
    ));
    expect(find.text('Scan a gas meter'), findsOneWidget);
    expect(find.byKey(const Key('pick-camera')), findsOneWidget);
    expect(find.byKey(const Key('pick-gallery')), findsOneWidget);
    expect(find.byKey(const Key('reading-card')), findsNothing);
  });

  testWidgets('gallery pick shows loading then reading and serial values', (tester) async {
    useTallViewport(tester);
    final completer = Completer<PipelineResult>();
    final handle = tester.ensureSemantics();
    await tester.pumpWidget(GasMeterOcrApp(
      runner: (bytes, name) => completer.future,
      imagePicker: (source) async => kTinyPng,
    ));
    await tester.tap(find.byKey(const Key('pick-gallery')));
    await tester.pump();
    await tester.pump();
    expect(find.byKey(const Key('ocr-loading')), findsOneWidget);
    expect(find.byKey(const Key('reading-card')), findsNothing);

    completer.complete(buildResult());
    await tester.pumpAndSettle();

    expect(find.byKey(const Key('ocr-loading')), findsNothing);
    expect(find.byKey(const Key('overall-status')), findsOneWidget);
    expect(find.text('SUCCESS'), findsOneWidget);
    expect(find.byKey(const Key('reading-value')), findsOneWidget);
    expect(find.text('01000.001'), findsOneWidget);
    expect(find.text('20210603597376'), findsOneWidget);
    expect(find.text('Integer 01000 · Decimal 001'), findsOneWidget);
    expect(find.byKey(const Key('preview-overlay')), findsOneWidget);
    // Accessibility: result cards expose labelled semantics.
    expect(
      find.bySemanticsLabel(RegExp(r'Meter reading: 01000\.001, status DETECTED')),
      findsOneWidget,
    );
    expect(
      find.bySemanticsLabel(RegExp(r'Serial number: 20210603597376, status DETECTED')),
      findsOneWidget,
    );
    // Retry action re-runs OCR on the same image.
    expect(find.byKey(const Key('retry-analysis')), findsOneWidget);
    handle.dispose();
  });

  testWidgets('camera pick is used when camera button is tapped', (tester) async {
    useTallViewport(tester);
    ImageSource? requested;
    await tester.pumpWidget(GasMeterOcrApp(
      runner: (bytes, name) async => buildResult(),
      imagePicker: (source) async {
        requested = source;
        return kTinyPng;
      },
    ));
    await tester.tap(find.byKey(const Key('pick-camera')));
    await tester.pumpAndSettle();
    expect(requested, ImageSource.camera);
    expect(find.text('01000.001'), findsOneWidget);
  });

  testWidgets('cancelled picker keeps empty state without error', (tester) async {
    useTallViewport(tester);
    await tester.pumpWidget(GasMeterOcrApp(
      runner: (bytes, name) async => buildResult(),
      imagePicker: (source) async => null,
    ));
    await tester.tap(find.byKey(const Key('pick-gallery')));
    await tester.pumpAndSettle();
    expect(find.byKey(const Key('error-banner')), findsNothing);
    expect(find.byKey(const Key('ocr-loading')), findsNothing);
    expect(find.text('Scan a gas meter'), findsOneWidget);
  });

  testWidgets('runner exception shows error banner', (tester) async {
    useTallViewport(tester);
    await tester.pumpWidget(GasMeterOcrApp(
      runner: (bytes, name) async => throw StateError('model missing'),
      imagePicker: (source) async => kTinyPng,
    ));
    await tester.tap(find.byKey(const Key('pick-gallery')));
    await tester.pumpAndSettle();
    expect(find.byKey(const Key('error-banner')), findsOneWidget);
    expect(find.textContaining('model missing'), findsOneWidget);
    expect(find.byKey(const Key('reading-card')), findsNothing);
  });

  testWidgets('uncertain and not-found results are shown honestly', (tester) async {
    useTallViewport(tester);
    await tester.pumpWidget(GasMeterOcrApp(
      runner: (bytes, name) async => buildResult(
        overall: 'PARTIAL',
        readingStatus: 'UNCERTAIN',
        readingValue: null,
        integerPart: null,
        fractionalPart: null,
        readingConfidence: 0.37,
        readingBox: null,
        serialStatus: 'NOT_FOUND',
        serialValue: null,
        serialConfidence: 0.0,
        serialBox: null,
      ),
      imagePicker: (source) async => kTinyPng,
    ));
    await tester.tap(find.byKey(const Key('pick-gallery')));
    await tester.pumpAndSettle();
    expect(find.text('PARTIAL'), findsOneWidget);
    expect(find.text('UNCERTAIN'), findsOneWidget);
    expect(find.text('NOT_FOUND'), findsOneWidget);
    expect(find.text('Not confirmed'), findsOneWidget);
    expect(find.text('Not found'), findsOneWidget);
    expect(find.textContaining('No reliable value was found'), findsOneWidget);
    // Null boxes produce no overlay highlight.
    expect(find.byKey(const Key('preview-overlay')), findsOneWidget);
    final painter = tester
        .widget<CustomPaint>(find.byKey(const Key('preview-overlay')))
        .painter! as OcrBoxOverlayPainter;
    expect(painter.readingBox, isNull);
    expect(painter.serialBox, isNull);
  });

  testWidgets('invalid image response shows INVALID_IMAGE without values', (tester) async {
    useTallViewport(tester);
    await tester.pumpWidget(GasMeterOcrApp(
      runner: (bytes, name) async => buildResult(
        overall: 'INVALID_IMAGE',
        readingStatus: 'NOT_FOUND',
        serialStatus: 'NOT_FOUND',
        qualityStatus: 'INVALID_IMAGE',
        warnings: const ['decode_failed:decode_failed'],
        readingBox: null,
        serialBox: null,
      ),
      imagePicker: (source) async => kTinyPng,
    ));
    await tester.tap(find.byKey(const Key('pick-gallery')));
    await tester.pumpAndSettle();
    expect(find.text('INVALID_IMAGE'), findsWidgets);
    expect(find.byKey(const Key('reading-value')), findsOneWidget);
    expect(find.text('Not found'), findsNWidgets(2));
    expect(find.byKey(const Key('error-banner')), findsNothing);
  });

  testWidgets('initial image path runs automatically and shows file name', (tester) async {
    useTallViewport(tester);
    await tester.runAsync(() async {
      final dir = await Directory.systemTemp.createTemp('gas_ocr_widget_test');
      final file = File('${dir.path}/frame.png');
      await file.writeAsBytes(kTinyPng);
      var calls = 0;
      await tester.pumpWidget(GasMeterOcrApp(
        initialImagePath: file.path,
        runner: (bytes, name) async {
          calls++;
          return buildResult(
            overall: 'PARTIAL',
            readingStatus: 'UNCERTAIN',
            readingValue: null,
            integerPart: null,
            fractionalPart: null,
            readingBox: null,
          );
        },
      ));
      await tester.pump();
      await Future<void>.delayed(const Duration(milliseconds: 100));
      await tester.pumpAndSettle();
      expect(calls, 1);
      expect(find.byKey(const Key('reading-value')), findsOneWidget);
      expect(find.text('frame.png'), findsOneWidget);
      await dir.delete(recursive: true);
    });
  });

  testWidgets('initial image path with unreadable file shows error', (tester) async {
    useTallViewport(tester);
    await tester.runAsync(() async {
      await tester.pumpWidget(GasMeterOcrApp(
        initialImagePath: '/tmp/opencode/definitely-does-not-exist-gas-ocr.jpg',
        runner: (bytes, name) async => buildResult(),
      ));
      await tester.pump();
      await Future<void>.delayed(const Duration(milliseconds: 100));
      await tester.pumpAndSettle();
      expect(find.byKey(const Key('error-banner')), findsOneWidget);
      expect(find.textContaining('Could not read image file'), findsOneWidget);
    });
  });

  test('overlay painter repaints only when inputs change', () {
    final box = const OcrFirstBox(1, 2, 3, 4);
    final a = OcrBoxOverlayPainter(
        readingBox: box, serialBox: null, imageWidth: 100, imageHeight: 80);
    final b = OcrBoxOverlayPainter(
        readingBox: box, serialBox: null, imageWidth: 100, imageHeight: 80);
    final c = OcrBoxOverlayPainter(
        readingBox: null, serialBox: box, imageWidth: 100, imageHeight: 80);
    expect(a.shouldRepaint(a), isFalse);
    expect(a.shouldRepaint(b), isFalse);
    expect(a.shouldRepaint(c), isTrue);
  });

  test('invalid bytes produce a schema-valid INVALID_IMAGE response', () async {
    final pipeline = OcrFirstPipelineV3(
      fullOcr: (img) async => const [],
      cropRecognizer: (crop) async => (text: '0', confidence: 0.5),
    );
    final r = await pipeline.processBytes(Uint8List.fromList([1, 2, 3, 4]), sourceName: 'bad.bin');
    final parsed = OcrFirstResponse.parse(r.publicJson);
    expect(parsed.status, 'INVALID_IMAGE');
    expect(parsed.quality.status, 'INVALID_IMAGE');
    expect(parsed.meterReading.status, 'NOT_FOUND');
    expect(parsed.serialNumber.status, 'NOT_FOUND');
    expect(r.sourceWidth, 0);
  });
}
