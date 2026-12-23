// Shared helpers for the pure-Dart OCR-first port.
import 'dart:math' as math;

double dnum(Object? v, [double fallback = 0.0]) => v is num ? v.toDouble() : fallback;
int inum(Object? v, [int fallback = 0]) => v is num ? v.toInt() : fallback;
bool bval(Object? v, [bool fallback = false]) => v is bool ? v : fallback;
String sstr(Object? v, [String fallback = '']) => v == null ? fallback : v.toString();

double roundN(num v, int digits) {
  final f = math.pow(10, digits).toDouble();
  return (v.toDouble() * f).roundToDouble() / f;
}

double clip01(num v) => v.toDouble().clamp(0.0, 1.0);
bool finiteNum(num v) => v.isFinite;

Map<String, double> rbox(double x, double y, double w, double h) =>
    {'x': x, 'y': y, 'width': w, 'height': h};

/// Accepts [x, y, width, height] list or a map, returning a normalized box map.
Map<String, double>? boxFromList(Object? value) {
  if (value is List && value.length == 4) {
    return {
      'x': dnum(value[0]),
      'y': dnum(value[1]),
      'width': dnum(value[2]),
      'height': dnum(value[3]),
    };
  }
  if (value is Map) {
    return {
      'x': dnum(value['x']),
      'y': dnum(value['y']),
      'width': dnum(value['width']),
      'height': dnum(value['height']),
    };
  }
  return null;
}

List<double>? boxToList(Map? box) {
  if (box == null) return null;
  return [
    roundN(dnum(box['x']), 2),
    roundN(dnum(box['y']), 2),
    roundN(dnum(box['width']), 2),
    roundN(dnum(box['height']), 2),
  ];
}

Map<String, double> roundBox(Map box, [int digits = 2]) => {
      'x': roundN(dnum(box['x']), digits),
      'y': roundN(dnum(box['y']), digits),
      'width': roundN(dnum(box['width']), digits),
      'height': roundN(dnum(box['height']), digits),
    };

double iouBox(Map a, Map b) {
  final ix0 = math.max(dnum(a['x']), dnum(b['x']));
  final iy0 = math.max(dnum(a['y']), dnum(b['y']));
  final ix1 = math.min(dnum(a['x']) + dnum(a['width']), dnum(b['x']) + dnum(b['width']));
  final iy1 = math.min(dnum(a['y']) + dnum(a['height']), dnum(b['y']) + dnum(b['height']));
  final inter = math.max(0.0, ix1 - ix0) * math.max(0.0, iy1 - iy0);
  final union = dnum(a['width']) * dnum(a['height']) + dnum(b['width']) * dnum(b['height']) - inter;
  return union > 0 ? inter / union : 0.0;
}

double verticalOverlapRatio(Map a, Map b) {
  final overlap = math.max(
      0.0,
      math.min(dnum(a['y']) + dnum(a['height']), dnum(b['y']) + dnum(b['height'])) -
          math.max(dnum(a['y']), dnum(b['y'])));
  return overlap / math.max(1e-6, math.min(dnum(a['height']), dnum(b['height'])));
}

double horizontalGap(Map a, Map b) {
  if (dnum(a['x']) <= dnum(b['x'])) {
    return dnum(b['x']) - (dnum(a['x']) + dnum(a['width']));
  }
  return dnum(a['x']) - (dnum(b['x']) + dnum(b['width']));
}

Map<String, double> unionBox(Map a, Map b) {
  final x0 = math.min(dnum(a['x']), dnum(b['x']));
  final y0 = math.min(dnum(a['y']), dnum(b['y']));
  final x1 = math.max(dnum(a['x']) + dnum(a['width']), dnum(b['x']) + dnum(b['width']));
  final y1 = math.max(dnum(a['y']) + dnum(a['height']), dnum(b['y']) + dnum(b['height']));
  return roundBox(rbox(x0, y0, x1 - x0, y1 - y0));
}

Map<String, double> unionMany(List<Map<String, double>> boxes) {
  if (boxes.isEmpty) return rbox(0, 0, 0, 0);
  var x0 = dnum(boxes.first['x']);
  var y0 = dnum(boxes.first['y']);
  var x1 = x0 + dnum(boxes.first['width']);
  var y1 = y0 + dnum(boxes.first['height']);
  for (final b in boxes.skip(1)) {
    x0 = math.min(x0, dnum(b['x']));
    y0 = math.min(y0, dnum(b['y']));
    x1 = math.max(x1, dnum(b['x']) + dnum(b['width']));
    y1 = math.max(y1, dnum(b['y']) + dnum(b['height']));
  }
  return rbox(x0, y0, x1 - x0, y1 - y0);
}

List<String> stringList(Object? v) =>
    v is List ? v.map((e) => e.toString()).toList() : <String>[];

Map<String, dynamic> asDynMap(Object? v) =>
    v is Map ? v.map((k, val) => MapEntry(k.toString(), val)) : <String, dynamic>{};

Map<String, dynamic> deepCopyMap(Map src) => src.map((k, v) {
      if (v is Map) return MapEntry(k.toString(), deepCopyMap(v));
      if (v is List) {
        return MapEntry(k.toString(), v.map((e) => e is Map ? deepCopyMap(e) : e).toList());
      }
      return MapEntry(k.toString(), v);
    });
