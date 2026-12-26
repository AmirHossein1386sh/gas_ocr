import 'dart:convert';

/// Typed read-only view over the JSON contract returned by the Python engine.
class AnalysisResult {
  const AnalysisResult({
    required this.raw,
    required this.status,
    required this.action,
    required this.messageCode,
    required this.inferenceConfidence,
    required this.displayValue,
    required this.displayDigits,
    required this.displayMethod,
    required this.displayConfidence,
    required this.serialValue,
    required this.serialConfidence,
    required this.warnings,
    required this.totalMs,
  });

  factory AnalysisResult.fromJson(Map<String, dynamic> json) {
    final display = _map(json['display']);
    final serial = _map(json['serial']);
    final confidence = _map(json['confidence']);
    final timings = _map(json['timings_ms']);
    return AnalysisResult(
      raw: json,
      status: _str(json['status']),
      action: _str(json['action']),
      messageCode: _str(json['message_code']),
      inferenceConfidence: _double(confidence['inference']),
      displayValue: _str(display['value_str']),
      displayDigits: _str(display['digits']),
      displayMethod: _str(display['method']),
      displayConfidence:
          _double(display['effective_conf'] ?? display['ocr_conf']),
      serialValue: _str(serial['value_str']),
      serialConfidence:
          _double(serial['effective_conf'] ?? serial['ocr_conf']),
      warnings: _stringList(json['warnings']),
      totalMs: _totalMs(timings),
    );
  }

  /// Complete engine JSON, kept for the raw output panel.
  final Map<String, dynamic> raw;
  final String status;
  final String action;
  final String messageCode;
  final double? inferenceConfidence;
  final String displayValue;
  final String displayDigits;
  final String displayMethod;
  final double? displayConfidence;
  final String serialValue;
  final double? serialConfidence;
  final List<String> warnings;
  final double? totalMs;

  bool get isAccepted => status == 'ok' && action == 'accept';

  String get prettyJson => const JsonEncoder.withIndent('  ').convert(raw);
}

Map<String, dynamic> _map(Object? value) =>
    value is Map<String, dynamic> ? value : const <String, dynamic>{};

String _str(Object? value) => value == null ? '' : value.toString();

double? _double(Object? value) {
  if (value is num) return value.toDouble();
  if (value is String) return double.tryParse(value);
  return null;
}

List<String> _stringList(Object? value) {
  if (value is List) return value.map((item) => item.toString()).toList();
  return const <String>[];
}

double? _totalMs(Map<String, dynamic> timings) {
  final total = _double(timings['total']);
  if (total != null) return total;
  double sum = 0;
  for (final value in timings.values) {
    final numeric = _double(value);
    if (numeric != null) sum += numeric;
  }
  return timings.isEmpty ? null : sum;
}
