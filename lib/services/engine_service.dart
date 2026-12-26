import 'dart:async';
import 'dart:convert';

import 'package:flutter/services.dart';

import '../models/analysis_result.dart';

/// Raised when the native engine cannot load its models or report ready.
class EngineStartupException implements Exception {
  const EngineStartupException(this.message);

  final String message;

  @override
  String toString() => message;
}

/// Raised when an analysis request fails or returns an invalid payload.
class EngineRequestException implements Exception {
  const EngineRequestException(this.message);

  final String message;

  @override
  String toString() => message;
}

/// Client surface used by the UI; implemented by [NativeEngineService].
abstract class EngineClient {
  void start();
  Future<void> waitUntilReady();
  Future<AnalysisResult> analyze(Uint8List imageBytes);
}

/// Runs the on-device Kotlin/ONNX Runtime engine through the
/// `gas_ocr/engine` MethodChannel bridge (see `EngineBridge.kt`).
class NativeEngineService implements EngineClient {
  NativeEngineService({MethodChannel? channel})
      : _channel = channel ?? const MethodChannel('gas_ocr/engine');

  final MethodChannel _channel;

  bool _started = false;
  Object? _startError;

  @override
  void start() {
    if (_started) return;
    _started = true;
    _startError = null;
    // `start` only queues model loading on the native worker thread; readiness
    // is observed through the local `status` method without any timeout.
    unawaited(
      _channel.invokeMethod<void>('start').catchError((Object error) {
        _started = false;
        _startError = EngineStartupException(
          'ارسال فرمان شروع به موتور بومی ناموفق بود: $error',
        );
      }),
    );
  }

  @override
  Future<void> waitUntilReady() async {
    while (true) {
      final startError = _startError;
      if (startError != null) {
        _startError = null;
        throw startError;
      }
      Map<Object?, Object?> status;
      try {
        final raw = await _channel.invokeMethod<Object?>('status');
        status = raw is Map ? raw : const <Object?, Object?>{};
      } catch (error) {
        _started = false;
        throw EngineStartupException('وضعیت موتور بومی خوانده نشد: $error');
      }
      final state = status['state']?.toString() ?? 'starting';
      if (state == 'ready') return;
      if (state == 'failed') {
        _started = false;
        final detail = status['error']?.toString().trim() ?? '';
        throw EngineStartupException(
          'راه‌اندازی موتور ناموفق بود:\n'
          '${detail.isEmpty ? 'خطای نامشخص در بارگذاری مدل‌ها' : detail}',
        );
      }
      await Future<void>.delayed(const Duration(milliseconds: 100));
    }
  }

  @override
  Future<AnalysisResult> analyze(Uint8List imageBytes) async {
    final String? body;
    try {
      body = await _channel.invokeMethod<String>('analyze', <String, Object>{
        'bytes': imageBytes,
        'source': 'image',
      });
    } on PlatformException catch (error) {
      final detail = error.details?.toString().trim();
      throw EngineRequestException(
        'تحلیل بومی ناموفق بود: ${error.message ?? error.code}'
        '${detail == null || detail.isEmpty ? '' : '\n$detail'}',
      );
    } on MissingPluginException catch (error) {
      throw EngineRequestException('پل بومی موتور در دسترس نیست: $error');
    }
    if (body == null || body.isEmpty) {
      throw const EngineRequestException('پاسخ موتور خالی بود');
    }
    final Object? decoded;
    try {
      decoded = jsonDecode(body);
    } catch (error) {
      throw EngineRequestException('پاسخ موتور JSON معتبر نبود: $error');
    }
    if (decoded is! Map<String, dynamic>) {
      throw const EngineRequestException('پاسخ موتور JSON معتبر نبود');
    }
    return AnalysisResult.fromJson(decoded);
  }
}
