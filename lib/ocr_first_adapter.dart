// Thin pure-Dart adapter for the OCR-first public contract (gas-meter-ocr-3.0).
//
// The OCR-first pipeline runs outside Flutter (Python + PP-OCRv6_small ONNX) and
// returns the versioned public JSON. This adapter only validates that contract
// and exposes typed models for the app. It does not run OCR, does not import
// Flutter widgets and never carries raw OCR text or classifier evidence.
//
// Unlike the legacy "ocr-hybrid-2.0" adapter (ocr_hybrid_adapter.dart, kept
// unchanged), which rejects meterReading/serialNumber/text keys, this contract
// intentionally exposes:
//   - meterReading: value, integerPart, fractionalPart, boundingBox, confidence
//   - serialNumber: value, boundingBox, confidence
// all bounding boxes are in ORIGINAL_FRAME pixels of the stored image.
//
// Confidence values are heuristic scores, not calibrated probabilities.

import 'dart:convert';

const String kOcrFirstSchemaVersion = 'gas-meter-ocr-3.0';
const Set<String> kOcrFirstSupportedSchemaVersions = {kOcrFirstSchemaVersion};
const String kOcrFirstCoordinateSpace = 'ORIGINAL_FRAME';

const Set<String> _responseStatuses = {'SUCCESS', 'PARTIAL', 'NO_RESULT', 'INVALID_IMAGE'};
const Set<String> _qualityStatuses = {'ACCEPTABLE', 'DEGRADED', 'INSUFFICIENT', 'INVALID_IMAGE'};
const Set<String> _fieldStatuses = {'DETECTED', 'UNCERTAIN', 'NOT_FOUND'};

const Set<String> _topLevelKeys = {
  'schemaVersion',
  'coordinateSpace',
  'status',
  'orientation',
  'quality',
  'meterReading',
  'serialNumber',
};
const Set<String> _readingKeys = {'status', 'value', 'integerPart', 'fractionalPart', 'boundingBox', 'confidence'};
const Set<String> _serialKeys = {'status', 'value', 'boundingBox', 'confidence'};

/// Internal diagnostic keys that must never appear in the public payload.
const Set<String> _forbiddenInternalKeys = {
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
  'groups',
};

bool isSupportedOcrFirstSchemaVersion(Object? value) =>
    value is String && kOcrFirstSupportedSchemaVersions.contains(value);

void _rejectForbiddenKeys(Object? value, String path) {
  if (value is Map) {
    for (final entry in value.entries) {
      final key = entry.key.toString();
      if (_forbiddenInternalKeys.contains(key)) {
        throw FormatException('Internal OCR diagnostics are not part of gas-meter-ocr-3.0: $path.$key');
      }
      _rejectForbiddenKeys(entry.value, '$path.$key');
    }
  } else if (value is List) {
    for (var i = 0; i < value.length; i++) {
      _rejectForbiddenKeys(value[i], '$path[$i]');
    }
  }
}

Map<String, dynamic> _asMap(Object? value, String name) {
  if (value is Map<String, dynamic>) return value;
  if (value is Map) return value.map((k, v) => MapEntry(k.toString(), v));
  throw FormatException('$name must be a JSON object');
}

void _requireExactKeys(Map<String, dynamic> map, Set<String> expected, String name) {
  final actual = map.keys.toSet();
  if (actual.length == expected.length && expected.every(actual.contains)) return;
  final missing = expected.difference(actual).toList()..sort();
  final extra = actual.difference(expected).toList()..sort();
  throw FormatException('$name keys mismatch: missing=$missing extra=$extra');
}

double _confidence(Object? value, String name) {
  if (value is! num || value.isNaN || value < 0 || value > 1) {
    throw FormatException('$name must be a number in [0, 1]');
  }
  return value.toDouble();
}

/// Axis-aligned box in ORIGINAL_FRAME pixels: [x, y, width, height].
class OcrFirstBox {
  const OcrFirstBox(this.x, this.y, this.width, this.height);

  final double x;
  final double y;
  final double width;
  final double height;

  double get right => x + width;
  double get bottom => y + height;

  static OcrFirstBox? fromJson(Object? value, String name) {
    if (value == null) return null;
    if (value is! List || value.length != 4 || value.any((v) => v is! num)) {
      throw FormatException('$name must be null or [x, y, width, height]');
    }
    return OcrFirstBox(
      (value[0] as num).toDouble(),
      (value[1] as num).toDouble(),
      (value[2] as num).toDouble(),
      (value[3] as num).toDouble(),
    );
  }

  /// Maps the box into a fitted preview rectangle (same fit as the legacy adapter).
  /// Returns four corner points [topRight, bottomRight, bottomLeft, topLeft]
  /// in preview widget pixels, or an empty list when the image size is unknown.
  List<List<double>> toPreview({
    required double imageWidth,
    required double imageHeight,
    required double previewLeft,
    required double previewTop,
    required double previewWidth,
    required double previewHeight,
    int rotationQuarterTurns = 0,
  }) {
    if (imageWidth <= 0 || imageHeight <= 0) return const [];
    double mapX(double px, double py) {
      switch (rotationQuarterTurns % 4) {
        case 1:
          return py;
        case 2:
          return imageWidth - px;
        case 3:
          return imageHeight - py;
        default:
          return px;
      }
    }

    double mapY(double px, double py) {
      switch (rotationQuarterTurns % 4) {
        case 1:
          return imageHeight - py;
        case 2:
          return imageHeight - py;
        case 3:
          return px;
        default:
          return py;
      }
    }

    final srcW = rotationQuarterTurns.isOdd ? imageHeight : imageWidth;
    final srcH = rotationQuarterTurns.isOdd ? imageWidth : imageHeight;
    final outW = rotationQuarterTurns.isOdd ? previewHeight : previewWidth;
    final outH = rotationQuarterTurns.isOdd ? previewWidth : previewHeight;
    final corners = <List<double>>[
      [mapX(right, y), mapY(right, y)],
      [mapX(right, bottom), mapY(right, bottom)],
      [mapX(x, bottom), mapY(x, bottom)],
      [mapX(x, y), mapY(x, y)],
    ];
    return [
      for (final c in corners) [previewLeft + c[0] * (outW / srcW), previewTop + c[1] * (outH / srcH)],
    ];
  }
}

class OcrFirstMeterReading {
  const OcrFirstMeterReading({
    required this.status,
    required this.value,
    required this.integerPart,
    required this.fractionalPart,
    required this.boundingBox,
    required this.confidence,
  });

  final String status; // DETECTED | UNCERTAIN | NOT_FOUND
  final String? value;
  final String? integerPart;
  final String? fractionalPart;
  final OcrFirstBox? boundingBox;
  final double confidence; // heuristic, not calibrated

  bool get detected => status == 'DETECTED';
  bool get hasFractionalPart => fractionalPart != null && fractionalPart!.isNotEmpty;

  factory OcrFirstMeterReading.fromJson(Object? raw) {
    final json = _asMap(raw, 'meterReading');
    _requireExactKeys(json, _readingKeys, 'meterReading');
    final status = json['status'];
    if (status is! String || !_fieldStatuses.contains(status)) {
      throw FormatException('meterReading.status invalid: $status');
    }
    final value = json['value'];
    final integerPart = json['integerPart'];
    final fractionalPart = json['fractionalPart'];
    final box = OcrFirstBox.fromJson(json['boundingBox'], 'meterReading.boundingBox');
    final confidence = _confidence(json['confidence'], 'meterReading.confidence');
    if (status == 'DETECTED') {
      if (value is! String || value.isEmpty) {
        throw const FormatException('meterReading.value must be non-empty when DETECTED');
      }
      if (integerPart is! String || integerPart.isEmpty) {
        throw const FormatException('meterReading.integerPart must be non-empty when DETECTED');
      }
      if (box == null) {
        throw const FormatException('meterReading.boundingBox is required when DETECTED');
      }
      final expected = fractionalPart is String && fractionalPart.isNotEmpty
          ? '$integerPart.$fractionalPart'
          : integerPart;
      if (value != expected) {
        throw const FormatException('meterReading.value does not match integerPart/fractionalPart');
      }
    } else {
      if (value != null || integerPart != null || fractionalPart != null) {
        throw FormatException('meterReading value parts must be null when $status');
      }
      if (status == 'NOT_FOUND' && box != null) {
        throw const FormatException('meterReading.boundingBox must be null when NOT_FOUND');
      }
    }
    return OcrFirstMeterReading(
      status: status,
      value: value as String?,
      integerPart: integerPart as String?,
      fractionalPart: fractionalPart as String?,
      boundingBox: box,
      confidence: confidence,
    );
  }
}

class OcrFirstSerialNumber {
  const OcrFirstSerialNumber({
    required this.status,
    required this.value,
    required this.boundingBox,
    required this.confidence,
  });

  final String status; // DETECTED | UNCERTAIN | NOT_FOUND
  final String? value;
  final OcrFirstBox? boundingBox;
  final double confidence; // heuristic, not calibrated

  bool get detected => status == 'DETECTED';

  factory OcrFirstSerialNumber.fromJson(Object? raw) {
    final json = _asMap(raw, 'serialNumber');
    _requireExactKeys(json, _serialKeys, 'serialNumber');
    final status = json['status'];
    if (status is! String || !_fieldStatuses.contains(status)) {
      throw FormatException('serialNumber.status invalid: $status');
    }
    final value = json['value'];
    final box = OcrFirstBox.fromJson(json['boundingBox'], 'serialNumber.boundingBox');
    final confidence = _confidence(json['confidence'], 'serialNumber.confidence');
    if (status == 'DETECTED') {
      if (value is! String || value.isEmpty) {
        throw const FormatException('serialNumber.value must be non-empty when DETECTED');
      }
      if (box == null) {
        throw const FormatException('serialNumber.boundingBox is required when DETECTED');
      }
    } else {
      if (value != null) {
        throw FormatException('serialNumber.value must be null when $status');
      }
      if (status == 'NOT_FOUND' && box != null) {
        throw const FormatException('serialNumber.boundingBox must be null when NOT_FOUND');
      }
    }
    return OcrFirstSerialNumber(
      status: status,
      value: value as String?,
      boundingBox: box,
      confidence: confidence,
    );
  }
}

class OcrFirstOrientation {
  const OcrFirstOrientation({required this.rotation, required this.confidence});

  /// 0 (stored orientation) or 180 (frame was rotated for OCR; boxes are still
  /// reported in ORIGINAL_FRAME).
  final int rotation;
  final double confidence; // heuristic from score margin, not calibrated

  factory OcrFirstOrientation.fromJson(Object? raw) {
    final json = _asMap(raw, 'orientation');
    _requireExactKeys(json, const {'rotation', 'confidence'}, 'orientation');
    final rotation = json['rotation'];
    if (rotation != 0 && rotation != 180) {
      throw FormatException('orientation.rotation must be 0 or 180: $rotation');
    }
    return OcrFirstOrientation(
      rotation: rotation as int,
      confidence: _confidence(json['confidence'], 'orientation.confidence'),
    );
  }
}

class OcrFirstQuality {
  const OcrFirstQuality({required this.status, required this.warnings});

  final String status; // ACCEPTABLE | DEGRADED | INSUFFICIENT | INVALID_IMAGE
  final List<String> warnings;

  bool get acceptable => status == 'ACCEPTABLE';

  factory OcrFirstQuality.fromJson(Object? raw) {
    final json = _asMap(raw, 'quality');
    _requireExactKeys(json, const {'status', 'warnings'}, 'quality');
    final status = json['status'];
    if (status is! String || !_qualityStatuses.contains(status)) {
      throw FormatException('quality.status invalid: $status');
    }
    final warnings = json['warnings'];
    if (warnings is! List || warnings.any((w) => w is! String)) {
      throw const FormatException('quality.warnings must be a list of strings');
    }
    return OcrFirstQuality(status: status, warnings: warnings.cast<String>().toList(growable: false));
  }
}

class OcrFirstResponse {
  const OcrFirstResponse({
    required this.schemaVersion,
    required this.status,
    required this.orientation,
    required this.quality,
    required this.meterReading,
    required this.serialNumber,
  });

  final String schemaVersion;
  final String status; // SUCCESS | PARTIAL | NO_RESULT | INVALID_IMAGE
  final OcrFirstOrientation orientation;
  final OcrFirstQuality quality;
  final OcrFirstMeterReading meterReading;
  final OcrFirstSerialNumber serialNumber;

  bool get hasReading => meterReading.detected;
  bool get hasSerialNumber => serialNumber.detected;
  bool get isUsable => status == 'SUCCESS' || status == 'PARTIAL';

  /// Parse and validate a public response JSON string.
  /// Throws [FormatException] for an unsupported version or malformed payload.
  static OcrFirstResponse parse(String jsonText) {
    final decoded = jsonDecode(jsonText);
    final root = _asMap(decoded, r'$');
    _rejectForbiddenKeys(root, r'$');
    final schemaVersion = root['schemaVersion'];
    if (!isSupportedOcrFirstSchemaVersion(schemaVersion)) {
      throw FormatException('Unsupported OCR-first schemaVersion: $schemaVersion');
    }
    _requireExactKeys(root, _topLevelKeys, r'$');
    if (root['coordinateSpace'] != kOcrFirstCoordinateSpace) {
      throw FormatException('coordinateSpace must be $kOcrFirstCoordinateSpace');
    }
    final status = root['status'];
    if (status is! String || !_responseStatuses.contains(status)) {
      throw FormatException('status invalid: $status');
    }
    final quality = OcrFirstQuality.fromJson(root['quality']);
    if (status == 'INVALID_IMAGE' && quality.status != 'INVALID_IMAGE') {
      throw const FormatException('status INVALID_IMAGE requires quality.status INVALID_IMAGE');
    }
    return OcrFirstResponse(
      schemaVersion: schemaVersion as String,
      status: status,
      orientation: OcrFirstOrientation.fromJson(root['orientation']),
      quality: quality,
      meterReading: OcrFirstMeterReading.fromJson(root['meterReading']),
      serialNumber: OcrFirstSerialNumber.fromJson(root['serialNumber']),
    );
  }
}
