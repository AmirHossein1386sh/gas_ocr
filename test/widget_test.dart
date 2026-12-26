import 'dart:typed_data';

import 'package:flutter/material.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:gas_ocr_android/models/analysis_result.dart';
import 'package:gas_ocr_android/pages/home_page.dart';
import 'package:gas_ocr_android/services/engine_service.dart';
import 'package:gas_ocr_android/widgets/result_card.dart';

import 'support/sample_result.dart';

class _FakeEngine implements EngineClient {
  _FakeEngine({this.startupError});

  final Object? startupError;
  int startCalls = 0;
  int analyzeCalls = 0;

  @override
  void start() {
    startCalls++;
  }

  @override
  Future<void> waitUntilReady() async {
    final error = startupError;
    if (error != null) throw error;
  }

  @override
  Future<AnalysisResult> analyze(Uint8List imageBytes) async {
    analyzeCalls++;
    return AnalysisResult.fromJson(sampleEngineJson());
  }
}

void main() {
  testWidgets('home page shows ready engine and capture buttons', (
    tester,
  ) async {
    final engine = _FakeEngine();
    await tester.pumpWidget(MaterialApp(home: HomePage(engine: engine)));
    await tester.pumpAndSettle();

    expect(engine.startCalls, 1);
    expect(find.text('آزمایشگاه OCR کنتور گاز'), findsOneWidget);
    expect(find.text('موتور آماده'), findsOneWidget);
    expect(find.text('دوربین'), findsOneWidget);
    expect(find.text('گالری'), findsOneWidget);
    expect(find.text('نتیجه موتور'), findsNothing);
  });

  testWidgets('home page shows startup error with retry', (tester) async {
    final engine = _FakeEngine(
      startupError: const EngineStartupException('boom from python'),
    );
    await tester.pumpWidget(MaterialApp(home: HomePage(engine: engine)));
    await tester.pumpAndSettle();

    expect(find.text('موتور آماده نشد'), findsOneWidget);
    expect(find.textContaining('boom from python'), findsOneWidget);
    expect(find.text('تلاش دوباره'), findsOneWidget);
    final cameraButton = tester.widget<FilledButton>(
      find.ancestor(
        of: find.text('دوربین'),
        matching: find.byType(FilledButton),
      ),
    );
    expect(cameraButton.onPressed, isNull);
  });

  testWidgets('result card renders the engine output and raw JSON', (
    tester,
  ) async {
    final result = AnalysisResult.fromJson(sampleEngineJson());
    await tester.pumpWidget(
      MaterialApp(
        home: Scaffold(
          body: SingleChildScrollView(child: ResultCard(result: result)),
        ),
      ),
    );

    expect(find.text('نتیجه موتور'), findsOneWidget);
    expect(find.text('00041.838'), findsOneWidget);
    expect(find.text('00041838'), findsOneWidget);
    expect(find.text('mechanical_slots'), findsOneWidget);
    expect(find.text('20240404195529'), findsOneWidget);
    expect(find.text('accept'), findsWidgets);
    expect(find.textContaining('"value_str": "00041.838"'), findsOneWidget);
  });
}
