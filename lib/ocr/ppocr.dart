import 'dart:convert';
import 'dart:math' as math;
import 'dart:typed_data';

import 'package:flutter/services.dart' show rootBundle;
import 'package:flutter_onnxruntime/flutter_onnxruntime.dart';

import 'image_utils.dart';

class DetBox {
  DetBox(this.x0, this.y0, this.x1, this.y1, this.score);

  final double x0;
  final double y0;
  final double x1;
  final double y1;
  final double score;

  double get width => x1 - x0;
  double get height => y1 - y0;
  double get cx => (x0 + x1) / 2;
  double get cy => (y0 + y1) / 2;

  Map<String, dynamic> toJson() => {
        'x0': x0,
        'y0': y0,
        'x1': x1,
        'y1': y1,
        'score': score,
      };
}

class OcrToken {
  OcrToken({
    required this.text,
    required this.confidence,
    required this.box,
    this.detConfidence = 0.0,
  });

  final String text;
  final double confidence;

  /// Box in the frame passed to OCR (ORIGINAL_FRAME when full-image OCR runs there).
  final DetBox box;
  final double detConfidence;

  Map<String, dynamic> toJson() => {
        'text': text,
        'confidence': confidence,
        'detConfidence': detConfidence,
        'box': [box.x0, box.y0, box.x1, box.y1],
      };
}

/// PP-OCRv6_small detector + recognizer running locally through ONNX Runtime.
/// Implements the same tensor preprocessing, DB box post-processing (axis-aligned
/// variant) and CTC decoding as the Python host baseline.
class PpOcrEngine {
  PpOcrEngine._(this._det, this._rec, this._chars);

  static const String detAsset = 'assets/models/ppocrv6_small_det.onnx';
  static const String recAsset = 'assets/models/ppocrv6_small_rec.onnx';
  static const String charsAsset = 'assets/models/ppocrv6_small_rec_chars.json';

  static const double detThresh = 0.2;
  static const double detBoxThresh = 0.45;
  static const double detUnclipRatio = 1.4;
  static const int detLimitSide = 736;
  static const int recHeight = 48;
  static const int recMaxWidth = 3200;

  final OrtSession _det;
  final OrtSession _rec;
  final List<String> _chars;

  late final String _detInput = _det.inputNames.first;
  late final String _recInput = _rec.inputNames.first;

  static Future<PpOcrEngine> load({int threads = 4}) async {
    final ort = OnnxRuntime();
    final options = OrtSessionOptions(intraOpNumThreads: threads, interOpNumThreads: 1);
    final det = await ort.createSessionFromAsset(detAsset, options: options);
    final rec = await ort.createSessionFromAsset(recAsset, options: options);
    final charsJson = await rootBundle.loadString(charsAsset);
    final chars = (jsonDecode(charsJson) as List).map((e) => e.toString()).toList();
    return PpOcrEngine._(det, rec, chars);
  }

  Future<void> close() async {
    await _det.close();
    await _rec.close();
  }

  Future<void> warmup() async {
    final blank = BgrImage(160, 64, Uint8List(160 * 64 * 3)..fillRange(0, 160 * 64 * 3, 230));
    await recognizeCrop(blank);
    await detectAndRecognize(blank);
  }

  // ------------------------------------------------------------------ det
  Future<List<DetBox>> detect(BgrImage img) async {
    final h = img.height;
    final w = img.width;
    final ratio = math.max(h, w) > detLimitSide ? detLimitSide / math.max(h, w) : 1.0;
    var rw = (w * ratio).round();
    var rh = (h * ratio).round();
    rw = math.max(32, (rw / 32.0).round() * 32);
    rh = math.max(32, (rh / 32.0).round() * 32);

    // Resize (BGR uint8) then normalize into CHW float tensor.
    final resized = resizeBilinear(img, rw, rh);
    final plane = rw * rh;
    final tensor = Float32List(3 * plane);
    const mean = [0.485, 0.456, 0.406]; // applied to B, G, R channels in order
    const std = [0.229, 0.224, 0.225];
    final bytes = resized.bytes;
    for (var p = 0, i = 0; p < plane; p++, i += 3) {
      tensor[p] = (bytes[i] / 255.0 - mean[0]) / std[0];
      tensor[plane + p] = (bytes[i + 1] / 255.0 - mean[1]) / std[1];
      tensor[plane * 2 + p] = (bytes[i + 2] / 255.0 - mean[2]) / std[2];
    }

    final input = await OrtValue.fromList(tensor, [1, 3, rh, rw]);
    Map<String, OrtValue> outputs;
    try {
      outputs = await _det.run({_detInput: input});
    } finally {
      await input.dispose();
    }
    final outValue = outputs.values.first;
    final shape = outValue.shape;
    final raw = await outValue.asFlattenedList();
    await outValue.dispose();
    for (final other in outputs.values) {
      if (other.id != outValue.id) await other.dispose();
    }
    final ph = shape.length >= 3 ? shape[shape.length - 2] : rh;
    final pw = shape.length >= 2 ? shape[shape.length - 1] : rw;
    final prob = Float32List(ph * pw);
    for (var i = 0; i < prob.length && i < raw.length; i++) {
      prob[i] = (raw[i] as num).toDouble();
    }
    return _dbPostprocess(prob, pw, ph, w, h);
  }

  List<DetBox> _dbPostprocess(Float32List prob, int pw, int ph, int origW, int origH) {
    final n = pw * ph;
    final mask = Uint8List(n);
    for (var i = 0; i < n; i++) {
      mask[i] = prob[i] > detThresh ? 1 : 0;
    }
    final visited = Uint8List(n);
    final stack = Int32List(n);
    final boxes = <DetBox>[];
    for (var start = 0; start < n; start++) {
      if (mask[start] == 0 || visited[start] != 0) continue;
      var sp = 0;
      stack[sp++] = start;
      visited[start] = 1;
      var minX = pw, maxX = 0, minY = ph, maxY = 0;
      var count = 0;
      var sumProb = 0.0;
      while (sp > 0) {
        final idx = stack[--sp];
        final x = idx % pw;
        final y = idx ~/ pw;
        count++;
        sumProb += prob[idx];
        if (x < minX) minX = x;
        if (x > maxX) maxX = x;
        if (y < minY) minY = y;
        if (y > maxY) maxY = y;
        for (var dy = -1; dy <= 1; dy++) {
          final ny = y + dy;
          if (ny < 0 || ny >= ph) continue;
          for (var dx = -1; dx <= 1; dx++) {
            if (dx == 0 && dy == 0) continue;
            final nx = x + dx;
            if (nx < 0 || nx >= pw) continue;
            final ni = ny * pw + nx;
            if (mask[ni] != 0 && visited[ni] == 0) {
              visited[ni] = 1;
              stack[sp++] = ni;
            }
          }
        }
      }
      if (count < 3) continue;
      final score = sumProb / count;
      if (score < detBoxThresh) continue;
      final bw = (maxX - minX + 1).toDouble();
      final bh = (maxY - minY + 1).toDouble();
      if (math.min(bw, bh) < 3) continue;
      final area = bw * bh;
      final peri = 2 * (bw + bh);
      if (peri <= 1e-6) continue;
      final dist = area * detUnclipRatio / peri;
      final bx0 = (minX - dist) / pw * origW;
      final by0 = (minY - dist) / ph * origH;
      final bx1 = (maxX + 1 + dist) / pw * origW;
      final by1 = (maxY + 1 + dist) / ph * origH;
      final x0 = bx0.clamp(0.0, origW.toDouble());
      final y0 = by0.clamp(0.0, origH.toDouble());
      final x1 = bx1.clamp(0.0, origW.toDouble());
      final y1 = by1.clamp(0.0, origH.toDouble());
      if (x1 - x0 <= 3 || y1 - y0 <= 3) continue;
      boxes.add(DetBox(x0, y0, x1, y1, score));
    }
    boxes.sort((a, b) => a.y0 != b.y0 ? a.y0.compareTo(b.y0) : a.x0.compareTo(b.x0));
    return boxes;
  }

  // ------------------------------------------------------------------ rec
  Future<Map<String, dynamic>> _recRaw(BgrImage crop) async {
    final h = crop.height;
    final w = crop.width;
    final aspect = w / math.max(1, h);
    var newW = (recHeight * aspect).ceil();
    if (newW < 1) newW = 1;
    if (newW > recMaxWidth) newW = recMaxWidth;
    final resized = resizeBilinear(crop, newW, recHeight);
    const plane = recHeight;
    final tensor = Float32List(3 * plane * newW);
    final p = plane * newW;
    final bytes = resized.bytes;
    for (var i = 0, j = 0; i < plane * newW; i++, j += 3) {
      // BGR source -> RGB tensor normalized to [-1, 1]
      tensor[i] = bytes[j + 2] / 127.5 - 1.0;
      tensor[p + i] = bytes[j + 1] / 127.5 - 1.0;
      tensor[2 * p + i] = bytes[j] / 127.5 - 1.0;
    }
    final input = await OrtValue.fromList(tensor, [1, 3, recHeight, newW]);
    Map<String, OrtValue> outputs;
    try {
      outputs = await _rec.run({_recInput: input});
    } finally {
      await input.dispose();
    }
    final outValue = outputs.values.first;
    final shape = outValue.shape;
    final raw = await outValue.asFlattenedList();
    await outValue.dispose();
    for (final other in outputs.values) {
      if (other.id != outValue.id) await other.dispose();
    }
    final steps = shape.length >= 3 ? shape[1] : (shape.length == 2 ? shape[0] : 0);
    final classes = shape.isNotEmpty ? shape.last : 0;
    if (steps <= 0 || classes <= 0) return {'text': '', 'confidence': 0.0};
    final chars = StringBuffer();
    final kept = <double>[];
    var prev = -1;
    for (var t = 0; t < steps; t++) {
      final base = t * classes;
      var best = 0;
      var bestVal = double.negativeInfinity;
      for (var c = 0; c < classes && base + c < raw.length; c++) {
        final v = (raw[base + c] as num).toDouble();
        if (v > bestVal) {
          bestVal = v;
          best = c;
        }
      }
      if (best != 0 && best != prev) {
        if (best < _chars.length) {
          chars.write(_chars[best]);
          kept.add(bestVal);
        }
      }
      prev = best;
    }
    final conf = kept.isEmpty ? 0.0 : kept.reduce((a, b) => a + b) / kept.length;
    return {'text': chars.toString(), 'confidence': conf.clamp(0.0, 1.0)};
  }

  /// Recognizes a line crop directly (no detector), like OCR-first crop recovery.
  Future<({String text, double confidence})> recognizeCrop(BgrImage crop) async {
    var c = crop;
    if (c.width < 2 || c.height < 2) return (text: '', confidence: 0.0);
    if (c.height / c.width >= 1.5) c = c.rotate90CounterClockwise();
    final r = await _recRaw(c);
    return (text: r['text'] as String, confidence: (r['confidence'] as num).toDouble());
  }

  Future<List<OcrToken>> recognizeBoxes(BgrImage img, List<DetBox> boxes) async {
    final tokens = <OcrToken>[];
    for (final b in boxes) {
      final x = b.x0.floor().clamp(0, img.width - 1);
      final y = b.y0.floor().clamp(0, img.height - 1);
      final w = math.max(1, (b.x1.ceil() - x).clamp(0, img.width - x));
      final h = math.max(1, (b.y1.ceil() - y).clamp(0, img.height - y));
      var crop = img.crop(x, y, w, h);
      if (crop.height / crop.width >= 1.5) crop = crop.rotate90CounterClockwise();
      final r = await _recRaw(crop);
      tokens.add(OcrToken(
        text: r['text'] as String,
        confidence: (r['confidence'] as num).toDouble(),
        box: b,
        detConfidence: b.score,
      ));
    }
    return tokens;
  }

  /// Full-image OCR: detect text boxes then recognize each crop.
  Future<List<OcrToken>> detectAndRecognize(BgrImage img) async {
    final boxes = await detect(img);
    return recognizeBoxes(img, boxes);
  }
}
