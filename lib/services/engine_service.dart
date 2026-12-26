import 'dart:async';
import 'dart:convert';
import 'dart:io';
import 'dart:typed_data';

import 'package:serious_python/serious_python.dart';

import '../models/analysis_result.dart';

/// Raised when the embedded Python bridge cannot start or report ready.
class EngineStartupException implements Exception {
  const EngineStartupException(this.message);

  final String message;

  @override
  String toString() => message;
}

/// Raised when an analysis request fails or returns a non-200 response.
class EngineRequestException implements Exception {
  const EngineRequestException(this.message);

  final String message;

  @override
  String toString() => message;
}

/// Client surface used by the UI; implemented by [PythonEngineService].
abstract class EngineClient {
  void start();
  Future<void> waitUntilReady();
  Future<AnalysisResult> analyze(Uint8List imageBytes);
}

/// Runs the unmodified Python engine via Serious Python and calls its loopback
/// HTTP bridge (see `python_app/main.py`).
class PythonEngineService implements EngineClient {
  PythonEngineService({this.port = 55001});

  final int port;

  bool _started = false;
  Object? _startError;

  Uri _uri(String path) => Uri.parse('http://127.0.0.1:$port$path');

  @override
  void start() {
    if (_started) return;
    _started = true;
    _startError = null;
    // With sync=false the future resolves once the Python worker thread has
    // been spawned (or failed to spawn), not when main.py exits.
    unawaited(
      SeriousPython.run(
        environmentVariables: <String, String>{'GAS_OCR_PORT': '$port'},
      ).then<void>(
        (result) {
          if (result != null) {
            _started = false;
            _startError = EngineStartupException(
              'اجرای پایتون ناموفق بود: $result',
            );
          }
        },
        onError: (Object error, StackTrace stackTrace) {
          _started = false;
          _startError = EngineStartupException('خطا در اجرای پایتون: $error');
        },
      ),
    );
  }

  @override
  Future<void> waitUntilReady({
    Duration timeout = const Duration(seconds: 120),
  }) async {
    final deadline = DateTime.now().add(timeout);
    Object? lastError;
    while (DateTime.now().isBefore(deadline)) {
      final startError = _startError;
      if (startError != null) {
        _startError = null;
        throw startError;
      }
      try {
        final body = await _request(
          'GET',
          '/health',
          timeout: const Duration(seconds: 3),
        );
        final payload = jsonDecode(body);
        if (payload is Map<String, dynamic>) {
          if (payload['ok'] == true) return;
          final detail = payload['error'];
          if (detail != null && detail.toString().trim().isNotEmpty) {
            throw EngineStartupException(
              'راهاندازی موتور ناموفق بود:\n$detail',
            );
          }
        }
      } on EngineStartupException {
        rethrow;
      } catch (error) {
        lastError = error;
      }
      await Future<void>.delayed(const Duration(milliseconds: 400));
    }
    throw EngineStartupException(
      'موتور OCR در زمان مقرر آماده نشد'
      '${lastError == null ? '' : ' ($lastError)'}',
    );
  }

  @override
  Future<AnalysisResult> analyze(Uint8List imageBytes) async {
    final body = await _request(
      'POST',
      '/analyze',
      body: imageBytes,
      timeout: const Duration(minutes: 3),
    );
    final decoded = jsonDecode(body);
    if (decoded is! Map<String, dynamic>) {
      throw const EngineRequestException('پاسخ موتور JSON معتبر نبود');
    }
    return AnalysisResult.fromJson(decoded);
  }

  Future<String> _request(
    String method,
    String path, {
    Uint8List? body,
    required Duration timeout,
  }) async {
    final client = HttpClient()
      ..connectionTimeout = const Duration(seconds: 3);
    try {
      final request = await client.openUrl(method, _uri(path)).timeout(timeout);
      if (body != null) {
        request.headers.contentType = ContentType.binary;
        request.headers.contentLength = body.length;
        request.add(body);
      }
      final response = await request.close().timeout(timeout);
      final text =
          await response.transform(utf8.decoder).join().timeout(timeout);
      if (response.statusCode != HttpStatus.ok) {
        throw EngineRequestException(_describeError(response.statusCode, text));
      }
      return text;
    } on EngineRequestException {
      rethrow;
    } on TimeoutException {
      throw const EngineRequestException('پاسخ موتور بیش از حد طول کشید');
    } on SocketException catch (error) {
      throw EngineRequestException('اتصال به موتور برقرار نشد: ${error.message}');
    } finally {
      client.close(force: true);
    }
  }

  String _describeError(int statusCode, String body) {
    try {
      final decoded = jsonDecode(body);
      if (decoded is Map<String, dynamic>) {
        final message = decoded['message'] ?? decoded['detail'] ?? decoded['error'];
        if (message != null) {
          return 'خطای موتور (HTTP $statusCode): $message';
        }
      }
    } catch (_) {
      // Fall through to the raw body.
    }
    return 'خطای موتور (HTTP $statusCode): $body';
  }
}
