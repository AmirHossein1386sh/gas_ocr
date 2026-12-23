import 'dart:math' as math;
import 'dart:typed_data';

import 'package:image/image.dart' as img;

/// Planar-agnostic BGR image buffer (OpenCV-style channel order).
class BgrImage {
  BgrImage(this.width, this.height, this.bytes)
      : assert(bytes.length == width * height * 3);

  final int width;
  final int height;
  final Uint8List bytes;

  int get length => width * height;

  BgrImage copy() => BgrImage(width, height, Uint8List.fromList(bytes));

  /// Pixel at (x, y) as [b, g, r].
  (int, int, int) pixel(int x, int y) {
    final i = (y * width + x) * 3;
    return (bytes[i], bytes[i + 1], bytes[i + 2]);
  }

  /// 180-degree rotation (used for the 0/180 reading-orientation hypotheses).
  BgrImage rotate180() {
    final out = Uint8List(bytes.length);
    final rowBytes = width * 3;
    for (var y = 0; y < height; y++) {
      final srcRow = (height - 1 - y) * rowBytes;
      final dstRow = y * rowBytes;
      for (var x = 0; x < width; x++) {
        final si = srcRow + (width - 1 - x) * 3;
        final di = dstRow + x * 3;
        out[di] = bytes[si];
        out[di + 1] = bytes[si + 1];
        out[di + 2] = bytes[si + 2];
      }
    }
    return BgrImage(width, height, out);
  }

  BgrImage crop(int x, int y, int w, int h) {
    final x0 = x.clamp(0, width);
    final y0 = y.clamp(0, height);
    final x1 = (x + w).clamp(x0, width);
    final y1 = (y + h).clamp(y0, height);
    final rw = math.max(1, x1 - x0);
    final rh = math.max(1, y1 - y0);
    final out = Uint8List(rw * rh * 3);
    for (var row = 0; row < rh; row++) {
      final si = ((y0 + row) * width + x0) * 3;
      out.setRange(row * rw * 3, (row + 1) * rw * 3, bytes, si);
    }
    return BgrImage(rw, rh, out);
  }

  BgrImage rotate90CounterClockwise() {
    // dst(x', y') = src(x', W - 1 - y') for dst size H x W -> wait:
    // dst width = src height, dst height = src width.
    final dw = height;
    final dh = width;
    final out = Uint8List(dw * dh * 3);
    for (var y = 0; y < dh; y++) {
      for (var x = 0; x < dw; x++) {
        final sy = x;
        final sx = width - 1 - y;
        final si = (sy * width + sx) * 3;
        final di = (y * dw + x) * 3;
        out[di] = bytes[si];
        out[di + 1] = bytes[si + 1];
        out[di + 2] = bytes[si + 2];
      }
    }
    return BgrImage(dw, dh, out);
  }

  Uint8List toGray() {
    final out = Uint8List(width * height);
    for (var i = 0, p = 0; i < out.length; i++, p += 3) {
      // OpenCV BGR2GRAY: 0.114 B + 0.587 G + 0.299 R
      out[i] = ((bytes[p] * 114 + bytes[p + 1] * 587 + bytes[p + 2] * 299) / 1000).round().clamp(0, 255);
    }
    return out;
  }
}

/// Decodes JPEG/PNG bytes to BGR, applying EXIF orientation to the working frame.
/// Returns null when the bytes are not a decodable image.
BgrImage? decodeImageBytesBgr(Uint8List data) {
  if (data.isEmpty) return null;
  img.Image? decoded;
  try {
    decoded = img.decodeImage(data);
  } catch (_) {
    return null;
  }
  if (decoded == null || decoded.width == 0 || decoded.height == 0) return null;
  final oriented = img.bakeOrientation(decoded);
  final bgr = oriented.getBytes(order: img.ChannelOrder.bgr);
  return BgrImage(oriented.width, oriented.height, Uint8List.fromList(bgr));
}

/// Bilinear resize to [dstW] x [dstH] (OpenCV INTER_LINEAR-like pixel-center mapping).
BgrImage resizeBilinear(BgrImage src, int dstW, int dstH) {
  if (src.width == dstW && src.height == dstH) return src.copy();
  final out = Uint8List(dstW * dstH * 3);
  final sx = src.width / dstW;
  final sy = src.height / dstH;
  for (var y = 0; y < dstH; y++) {
    final fy = (y + 0.5) * sy - 0.5;
    final y0 = fy.floor();
    final y1 = y0 + 1;
    final wy = fy - y0;
    final cy0 = y0.clamp(0, src.height - 1);
    final cy1 = y1.clamp(0, src.height - 1);
    for (var x = 0; x < dstW; x++) {
      final fx = (x + 0.5) * sx - 0.5;
      final x0 = fx.floor();
      final x1 = x0 + 1;
      final wx = fx - x0;
      final cx0 = x0.clamp(0, src.width - 1);
      final cx1 = x1.clamp(0, src.width - 1);
      final i00 = (cy0 * src.width + cx0) * 3;
      final i01 = (cy0 * src.width + cx1) * 3;
      final i10 = (cy1 * src.width + cx0) * 3;
      final i11 = (cy1 * src.width + cx1) * 3;
      final di = (y * dstW + x) * 3;
      for (var c = 0; c < 3; c++) {
        final top = src.bytes[i00 + c] * (1 - wx) + src.bytes[i01 + c] * wx;
        final bot = src.bytes[i10 + c] * (1 - wx) + src.bytes[i11 + c] * wx;
        out[di + c] = (top * (1 - wy) + bot * wy).round().clamp(0, 255);
      }
    }
  }
  return BgrImage(dstW, dstH, out);
}

/// Bilinear resize to a float RGB tensor normalized to [0, 1] (PP-OCR rec input style).
/// Used for fast crop scaling in recovery.
BgrImage resizeCrop(BgrImage src, int dstW, int dstH) => resizeBilinear(src, dstW, dstH);

double percentile(List<int> values, double p) {
  if (values.isEmpty) return 0;
  final sorted = List<int>.from(values)..sort();
  final rank = (p / 100.0) * (sorted.length - 1);
  final lo = rank.floor();
  final hi = rank.ceil();
  if (lo == hi) return sorted[lo].toDouble();
  return sorted[lo] + (sorted[hi] - sorted[lo]) * (rank - lo);
}

// ---------------------------------------------------------------------------
// Shared geometry and low-level image helpers (pure Dart, no native OpenCV)
// ---------------------------------------------------------------------------

class RectD {
  const RectD(this.x, this.y, this.w, this.h);
  final double x;
  final double y;
  final double w;
  final double h;

  double get right => x + w;
  double get bottom => y + h;
  Map<String, double> toXywh() => {'x': x, 'y': y, 'width': w, 'height': h};
  List<double> toList() => [x, y, w, h];
}

class RectI {
  const RectI(this.x, this.y, this.w, this.h);
  final int x;
  final int y;
  final int w;
  final int h;

  int get right => x + w;
  int get bottom => y + h;
  Map<String, double> toXywh() => {'x': x.toDouble(), 'y': y.toDouble(), 'width': w.toDouble(), 'height': h.toDouble()};
}

double _numOf(Map m, String k) => (m[k] as num).toDouble();

double iouXywh(Map a, Map b) {
  final ax = _numOf(a, 'x'), ay = _numOf(a, 'y'), aw = _numOf(a, 'width'), ah = _numOf(a, 'height');
  final bx = _numOf(b, 'x'), by = _numOf(b, 'y'), bw = _numOf(b, 'width'), bh = _numOf(b, 'height');
  final ix0 = math.max(ax, bx);
  final iy0 = math.max(ay, by);
  final ix1 = math.min(ax + aw, bx + bw);
  final iy1 = math.min(ay + ah, by + bh);
  final inter = math.max(0.0, ix1 - ix0) * math.max(0.0, iy1 - iy0);
  final union = aw * ah + bw * bh - inter;
  return union > 0 ? inter / union : 0.0;
}

double u8Percentile(Uint8List values, double p) {
  if (values.isEmpty) return 0;
  final hist = List<int>.filled(256, 0);
  for (final v in values) {
    hist[v]++;
  }
  final rank = (p / 100.0) * (values.length - 1);
  final lo = rank.floor();
  final hi = rank.ceil();
  int? loVal;
  int? hiVal;
  var seen = 0;
  for (var v = 0; v < 256; v++) {
    seen += hist[v];
    if (loVal == null && seen > lo) loVal = v;
    if (hiVal == null && seen > hi) {
      hiVal = v;
      break;
    }
  }
  loVal ??= 255;
  hiVal ??= loVal;
  return loVal + (hiVal - loVal) * (rank - lo);
}

double percentileOfRegion(Uint8List gray, int w, int h, int x0, int y0, int x1, int y1, double p) {
  final xa = x0.clamp(0, w);
  final ya = y0.clamp(0, h);
  final xb = x1.clamp(xa, w);
  final yb = y1.clamp(ya, h);
  if (xb <= xa || yb <= ya) return 0;
  final hist = List<int>.filled(256, 0);
  var n = 0;
  for (var y = ya; y < yb; y++) {
    var idx = y * w + xa;
    for (var x = xa; x < xb; x++, idx++) {
      hist[gray[idx]]++;
      n++;
    }
  }
  if (n == 0) return 0;
  final rank = (p / 100.0) * (n - 1);
  final lo = rank.floor();
  final hi = rank.ceil();
  var seen = 0;
  int? loVal;
  int? hiVal;
  for (var v = 0; v < 256; v++) {
    seen += hist[v];
    if (loVal == null && seen > lo) loVal = v;
    if (hiVal == null && seen > hi) {
      hiVal = v;
      break;
    }
  }
  loVal ??= 255;
  hiVal ??= loVal;
  return loVal + (hiVal - loVal) * (rank - lo);
}

double medianOfRegion(Uint8List gray, int w, int h, int x0, int y0, int x1, int y1) =>
    percentileOfRegion(gray, w, h, x0, y0, x1, y1, 50);

/// Integral image over a 0/1 mask or any byte value (sum, not average).
Int32List _integralU8(Uint8List values, int w, int h) {
  final iw = w + 1;
  final integ = Int32List(iw * (h + 1));
  for (var y = 0; y < h; y++) {
    var rowSum = 0;
    final src = y * w;
    final prev = y * iw;
    final cur = (y + 1) * iw;
    for (var x = 0; x < w; x++) {
      rowSum += values[src + x];
      integ[cur + x + 1] = integ[prev + x + 1] + rowSum;
    }
  }
  return integ;
}

int _rectSum(Int32List integ, int iw, int x0, int y0, int x1, int y1) =>
    integ[y1 * iw + x1] - integ[y0 * iw + x1] - integ[y1 * iw + x0] + integ[y0 * iw + x0];

/// Box blur of a gray image (clamped borders), O(N) via an integral image.
Uint8List boxBlurGray(Uint8List gray, int w, int h, int radius) {
  if (radius <= 0) return Uint8List.fromList(gray);
  final integ = _integralU8(gray, w, h);
  final iw = w + 1;
  final out = Uint8List(w * h);
  for (var y = 0; y < h; y++) {
    final y0 = math.max(0, y - radius);
    final y1 = math.min(h, y + radius + 1);
    for (var x = 0; x < w; x++) {
      final x0 = math.max(0, x - radius);
      final x1 = math.min(w, x + radius + 1);
      final sum = _rectSum(integ, iw, x0, y0, x1, y1);
      out[y * w + x] = (sum / ((x1 - x0) * (y1 - y0))).round().clamp(0, 255);
    }
  }
  return out;
}

/// Binary morphology with a rectangular kernel (OpenCV anchor = k // 2).
Uint8List morphologyBinary(Uint8List mask, int w, int h, int kw, int kh, {required bool dilate}) {
  final kWidth = math.max(1, kw);
  final kHeight = math.max(1, kh);
  final ax = kWidth ~/ 2;
  final ay = kHeight ~/ 2;
  final integ = _integralU8(mask, w, h);
  final iw = w + 1;
  final out = Uint8List(w * h);
  for (var y = 0; y < h; y++) {
    final y0 = math.max(0, y - ay);
    final y1 = math.min(h, y - ay + kHeight);
    for (var x = 0; x < w; x++) {
      final x0 = math.max(0, x - ax);
      final x1 = math.min(w, x - ax + kWidth);
      final sum = _rectSum(integ, iw, x0, y0, x1, y1);
      if (dilate) {
        out[y * w + x] = sum > 0 ? 1 : 0;
      } else {
        out[y * w + x] = sum == (x1 - x0) * (y1 - y0) ? 1 : 0;
      }
    }
  }
  return out;
}

Uint8List closeBinary(Uint8List mask, int w, int h, int kw, int kh) {
  final d = morphologyBinary(mask, w, h, kw, kh, dilate: true);
  return morphologyBinary(d, w, h, kw, kh, dilate: false);
}

Uint8List openBinary(Uint8List mask, int w, int h, int kw, int kh) {
  final e = morphologyBinary(mask, w, h, kw, kh, dilate: false);
  return morphologyBinary(e, w, h, kw, kh, dilate: true);
}

/// 8-connected component bounding boxes (OpenCV RETR_EXTERNAL boundingRect-like).
List<RectI> connectedComponents(Uint8List mask, int w, int h, {int minPixels = 1}) {
  final n = w * h;
  final visited = Uint8List(n);
  final stack = Int32List(n);
  final out = <RectI>[];
  for (var start = 0; start < n; start++) {
    if (mask[start] == 0 || visited[start] != 0) continue;
    var sp = 0;
    stack[sp++] = start;
    visited[start] = 1;
    var minX = w, maxX = 0, minY = h, maxY = 0, count = 0;
    while (sp > 0) {
      final idx = stack[--sp];
      final x = idx % w;
      final y = idx ~/ w;
      count++;
      if (x < minX) minX = x;
      if (x > maxX) maxX = x;
      if (y < minY) minY = y;
      if (y > maxY) maxY = y;
      for (var dy = -1; dy <= 1; dy++) {
        final ny = y + dy;
        if (ny < 0 || ny >= h) continue;
        for (var dx = -1; dx <= 1; dx++) {
          if (dx == 0 && dy == 0) continue;
          final nx = x + dx;
          if (nx < 0 || nx >= w) continue;
          final ni = ny * w + nx;
          if (mask[ni] != 0 && visited[ni] == 0) {
            visited[ni] = 1;
            stack[sp++] = ni;
          }
        }
      }
    }
    if (count >= minPixels) out.add(RectI(minX, minY, maxX - minX + 1, maxY - minY + 1));
  }
  return out;
}

/// OpenCV-style HSV red auxiliary mask: H<=18 || H>=155, S>=35, V>=25.
Uint8List hsvRedMask(BgrImage img) {
  final n = img.width * img.height;
  final out = Uint8List(n);
  final b = img.bytes;
  for (var i = 0, p = 0; i < n; i++, p += 3) {
    final bb = b[p], gg = b[p + 1], rr = b[p + 2];
    final maxc = math.max(rr, math.max(gg, bb));
    final minc = math.min(rr, math.min(gg, bb));
    final v = maxc;
    if (v < 25) continue;
    final delta = maxc - minc;
    final s = maxc == 0 ? 0 : ((delta * 255) / maxc).round();
    if (s < 35) continue;
    int h;
    if (delta == 0) {
      h = 0;
    } else if (maxc == rr) {
      h = (((gg - bb) * 30) / delta).round();
      if (h < 0) h += 180;
    } else if (maxc == gg) {
      h = (((bb - rr) * 30) / delta + 60).round();
    } else {
      h = (((rr - gg) * 30) / delta + 120).round();
    }
    h = h % 180;
    if (h <= 18 || h >= 155) out[i] = 1;
  }
  return out;
}

/// Converts a gray byte image to a 3-channel BGR image.
BgrImage grayToBgr(Uint8List gray, int w, int h) {
  final out = Uint8List(w * h * 3);
  for (var i = 0, p = 0; i < gray.length; i++, p += 3) {
    final v = gray[i];
    out[p] = v;
    out[p + 1] = v;
    out[p + 2] = v;
  }
  return BgrImage(w, h, out);
}

/// CLAHE-like local contrast equalization (tileGrid x tileGrid tiles, bilinear LUT blend).
Uint8List claheGray(Uint8List gray, int w, int h, {double clipLimit = 2.0, int tiles = 4}) {
  final tx = math.max(1, tiles);
  final ty = math.max(1, tiles);
  final tileW = (w / tx).ceil();
  final tileH = (h / ty).ceil();
  final luts = List<Uint8List>.generate(ty * tx, (_) => Uint8List(256));
  final tileAreas = List<int>.filled(ty * tx, 0);
  for (var tyi = 0; tyi < ty; tyi++) {
    for (var txi = 0; txi < tx; txi++) {
      final x0 = txi * tileW;
      final y0 = tyi * tileH;
      final x1 = math.min(w, x0 + tileW);
      final y1 = math.min(h, y0 + tileH);
      final hist = List<int>.filled(256, 0);
      var area = 0;
      for (var y = y0; y < y1; y++) {
        for (var x = x0; x < x1; x++) {
          hist[gray[y * w + x]]++;
          area++;
        }
      }
      final ti = tyi * tx + txi;
      tileAreas[ti] = area;
      if (area == 0) {
        for (var i = 0; i < 256; i++) {
          luts[ti][i] = i;
        }
        continue;
      }
      final limit = math.max(1, (clipLimit * area / 256.0).ceil());
      var excess = 0;
      for (var i = 0; i < 256; i++) {
        if (hist[i] > limit) {
          excess += hist[i] - limit;
          hist[i] = limit;
        }
      }
      final redistrib = excess ~/ 256;
      final rem = excess % 256;
      for (var i = 0; i < 256; i++) {
        hist[i] += redistrib + (i < rem ? 1 : 0);
      }
      var cum = 0;
      for (var i = 0; i < 256; i++) {
        cum += hist[i];
        luts[ti][i] = ((cum * 255) / area).round().clamp(0, 255);
      }
    }
  }
  final out = Uint8List(w * h);
  // Tile centers, OpenCV style: (tile index + 0.5) * tile step.
  double lutAt(int ti, int v) => luts[ti][v].toDouble();
  for (var y = 0; y < h; y++) {
    final fy = (y + 0.5) / tileH - 0.5;
    final y0 = fy.floor();
    final wy = fy - y0;
    final cy0 = y0.clamp(0, ty - 1);
    final cy1 = (y0 + 1).clamp(0, ty - 1);
    for (var x = 0; x < w; x++) {
      final fx = (x + 0.5) / tileW - 0.5;
      final x0 = fx.floor();
      final wx = fx - x0;
      final cx0 = x0.clamp(0, tx - 1);
      final cx1 = (x0 + 1).clamp(0, tx - 1);
      final v = gray[y * w + x];
      final v00 = lutAt(cy0 * tx + cx0, v), v01 = lutAt(cy0 * tx + cx1, v);
      final v10 = lutAt(cy1 * tx + cx0, v), v11 = lutAt(cy1 * tx + cx1, v);
      final top = v00 * (1 - wx) + v01 * wx;
      final bot = v10 * (1 - wx) + v11 * wx;
      out[y * w + x] = (top * (1 - wy) + bot * wy).round().clamp(0, 255);
    }
  }
  return out;
}

/// Adaptive Gaussian-ish threshold on gray: 255 when pixel > localMean - C else 0.
Uint8List adaptiveThresholdGray(Uint8List gray, int w, int h, int blockSize, int c, {int radius = 0}) {
  final r = radius > 0 ? radius : math.max(1, blockSize ~/ 2);
  final blurred = boxBlurGray(gray, w, h, r);
  final out = Uint8List(w * h);
  for (var i = 0; i < out.length; i++) {
    out[i] = gray[i] > blurred[i] - c ? 255 : 0;
  }
  return out;
}

/// Bicubic resize (OpenCV INTER_CUBIC-like, Catmull-Rom with a = -0.75).
/// Used for crop-band preprocessing to match the Python crop pipeline.
BgrImage resizeBicubic(BgrImage src, int dstW, int dstH) {
  if (src.width == dstW && src.height == dstH) return src.copy();
  final w = src.width, h = src.height;
  List<List<(int, double)>> axisWeights(int srcLen, int dstLen) {
    final scale = srcLen / dstLen;
    final out = <List<(int, double)>>[];
    for (var d = 0; d < dstLen; d++) {
      final f = (d + 0.5) * scale - 0.5;
      final base = f.floor();
      final taps = <(int, double)>[];
      var sum = 0.0;
      for (var k = base - 1; k <= base + 2; k++) {
        final wt = _cubicWeight(f - k);
        final clamped = k.clamp(0, srcLen - 1);
        taps.add((clamped, wt));
        sum += wt;
      }
      if (sum.abs() > 1e-12) {
        for (var i = 0; i < taps.length; i++) {
          taps[i] = (taps[i].$1, taps[i].$2 / sum);
        }
      }
      out.add(taps);
    }
    return out;
  }

  final xW = axisWeights(w, dstW);
  final yW = axisWeights(h, dstH);
  // Horizontal pass on float buffer (3 channels), then vertical pass.
  final tmp = Float32List(dstW * h * 3);
  final bytes = src.bytes;
  for (var y = 0; y < h; y++) {
    final rowBase = y * w * 3;
    for (var x = 0; x < dstW; x++) {
      final taps = xW[x];
      final o = (y * dstW + x) * 3;
      var b = 0.0, g = 0.0, r = 0.0;
      for (final t in taps) {
        final si = rowBase + t.$1 * 3;
        b += bytes[si] * t.$2;
        g += bytes[si + 1] * t.$2;
        r += bytes[si + 2] * t.$2;
      }
      tmp[o] = b;
      tmp[o + 1] = g;
      tmp[o + 2] = r;
    }
  }
  final out = Uint8List(dstW * dstH * 3);
  for (var y = 0; y < dstH; y++) {
    final taps = yW[y];
    for (var x = 0; x < dstW; x++) {
      var b = 0.0, g = 0.0, r = 0.0;
      for (final t in taps) {
        final si = (t.$1 * dstW + x) * 3;
        b += tmp[si] * t.$2;
        g += tmp[si + 1] * t.$2;
        r += tmp[si + 2] * t.$2;
      }
      final o = (y * dstW + x) * 3;
      out[o] = b.round().clamp(0, 255);
      out[o + 1] = g.round().clamp(0, 255);
      out[o + 2] = r.round().clamp(0, 255);
    }
  }
  return BgrImage(dstW, dstH, out);
}

double _cubicWeight(double x) {
  const a = -0.75;
  final ax = x.abs();
  if (ax <= 1.0) return (a + 2.0) * ax * ax * ax - (a + 3.0) * ax * ax + 1.0;
  if (ax < 2.0) return a * ax * ax * ax - 5.0 * a * ax * ax + 8.0 * a * ax - 4.0 * a;
  return 0.0;
}
