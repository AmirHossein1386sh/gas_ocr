// Port of ocr_first/quality.py: interpretable quality metrics, status thresholds
// and colour-preserving photometric enhancement (gamma, Lab CLAHE, unsharp).
import 'dart:math' as math;
import 'dart:typed_data';

import 'common.dart';
import 'image_utils.dart';

const String kQualityAcceptable = 'ACCEPTABLE';
const String kQualityDegraded = 'DEGRADED';
const String kQualityInsufficient = 'INSUFFICIENT';
const String kQualityInvalid = 'INVALID_IMAGE';

double _laplacianVariance(Uint8List gray, int w, int h) {
  if (w < 3 || h < 3) return 0.0;
  var sum = 0.0, sumSq = 0.0;
  var n = 0;
  for (var y = 0; y < h; y++) {
    final ym = y == 0 ? 0 : y - 1;
    final yp = y == h - 1 ? h - 1 : y + 1;
    for (var x = 0; x < w; x++) {
      final xm = x == 0 ? 0 : x - 1;
      final xp = x == w - 1 ? w - 1 : x + 1;
      final v = 4.0 * gray[y * w + x] -
          gray[ym * w + x] -
          gray[yp * w + x] -
          gray[y * w + xm] -
          gray[y * w + xp];
      sum += v;
      sumSq += v * v;
      n++;
    }
  }
  if (n == 0) return 0.0;
  final mean = sum / n;
  return math.max(0.0, sumSq / n - mean * mean);
}

Map<String, dynamic> qualityMetrics(BgrImage img) {
  final w = img.width, h = img.height;
  final grayFull = img.toGray();
  final scale = math.min(1.0, 1024.0 / math.max(1, math.max(w, h)));
  final Uint8List working;
  if (scale < 1.0) {
    final ww = math.max(1, (w * scale).round());
    final wh = math.max(1, (h * scale).round());
    working = resizeBilinear(img, ww, wh).toGray();
  } else {
    working = grayFull;
  }
  final ww = scale < 1.0 ? math.max(1, (w * scale).round()) : w;
  final wh = scale < 1.0 ? math.max(1, (h * scale).round()) : h;
  double mean = 0.0;
  for (final v in working) {
    mean += v;
  }
  mean /= math.max(1, working.length);
  final p5 = u8Percentile(working, 5);
  final p50 = u8Percentile(working, 50);
  final p95 = u8Percentile(working, 95);
  final lap = _laplacianVariance(working, ww, wh);
  var whiteClip = 0, blackClip = 0;
  for (final v in grayFull) {
    if (v >= 250) whiteClip++;
    if (v <= 5) blackClip++;
  }
  // Saturation / red fractions (diagnostic only; not used by quality checks).
  var satSum = 0.0, redCount = 0, redSatSum = 0.0;
  final bytes = img.bytes;
  final n = w * h;
  for (var i = 0, p = 0; i < n; i++, p += 3) {
    final b = bytes[p], g = bytes[p + 1], r = bytes[p + 2];
    final maxc = math.max(r, math.max(g, b));
    final minc = math.min(r, math.min(g, b));
    final sat = maxc == 0 ? 0 : ((maxc - minc) * 255 / maxc);
    satSum += sat;
    if (r > g + 15 && r > b + 10 && r > 60) {
      redCount++;
      redSatSum += sat;
    }
  }
  return {
    'width': w,
    'height': h,
    'minSide': math.min(w, h),
    'megapixels': roundN(w * h / 1e6, 3),
    'workingScale': roundN(scale, 4),
    'lumaMean': roundN(mean, 3),
    'lumaMedian': roundN(p50, 3),
    'lumaP5': roundN(p5, 3),
    'lumaP95': roundN(p95, 3),
    'contrastP95P5': roundN(p95 - p5, 3),
    'laplacianVariance': roundN(lap, 3),
    'edgeDensity': 0.0,
    'saturationMean': roundN(satSum / math.max(1, n) / 255.0, 4),
    'redFraction': roundN(redCount / math.max(1, n), 5),
    'redSaturationMean': roundN(redCount == 0 ? 0.0 : redSatSum / redCount / 255.0, 4),
    'whiteClipRatio': roundN(whiteClip / math.max(1, n), 5),
    'blackClipRatio': roundN(blackClip / math.max(1, n), 5),
    'colorChannels': 3,
  };
}

Map<String, dynamic> assessQuality(BgrImage img, Map<String, dynamic> cfg) {
  final q = asDynMap(cfg['quality']);
  final m = qualityMetrics(img);
  final insufficient = <String>[];
  final degraded = <String>[];
  final checks = <Map<String, dynamic>>[];
  void check(String name, bool failed, String severity, String detail) {
    checks.add({
      'name': name,
      'failed': failed,
      'severity': failed ? severity : null,
      'detail': detail,
    });
    if (failed) {
      if (severity == 'INSUFFICIENT') {
        insufficient.add(name);
      } else {
        degraded.add(name);
      }
    }
  }

  check('resolution_short_side', inum(m['minSide']) < inum(q['minShortSide']), 'INSUFFICIENT',
      'minSide ${m['minSide']} vs ${q['minShortSide']}');
  check('resolution_pixels', inum(m['width']) * inum(m['height']) < inum(q['minPixels']), 'INSUFFICIENT',
      'pixels ${inum(m['width']) * inum(m['height'])} vs ${q['minPixels']}');
  check('severe_soft', dnum(m['laplacianVariance']) < dnum(q['severeLaplacianVariance']), 'INSUFFICIENT',
      'laplacianVariance ${m['laplacianVariance']} vs ${q['severeLaplacianVariance']}');
  check('severe_dark', dnum(m['lumaMedian']) < dnum(q['severeLumaMedianLow']), 'INSUFFICIENT',
      'lumaMedian ${m['lumaMedian']} vs ${q['severeLumaMedianLow']}');
  check('severe_bright', dnum(m['lumaMedian']) > dnum(q['severeLumaMedianHigh']), 'INSUFFICIENT',
      'lumaMedian ${m['lumaMedian']} vs ${q['severeLumaMedianHigh']}');
  check('severe_white_clip', dnum(m['whiteClipRatio']) > dnum(q['severeWhiteClipRatio']), 'INSUFFICIENT',
      'whiteClipRatio ${m['whiteClipRatio']} vs ${q['severeWhiteClipRatio']}');
  check('severe_black_clip', dnum(m['blackClipRatio']) > dnum(q['severeBlackClipRatio']), 'INSUFFICIENT',
      'blackClipRatio ${m['blackClipRatio']} vs ${q['severeBlackClipRatio']}');
  check('soft', dnum(m['laplacianVariance']) < dnum(q['softLaplacianVariance']), 'DEGRADED',
      'laplacianVariance ${m['laplacianVariance']} vs ${q['softLaplacianVariance']}');
  check('dark', dnum(m['lumaMedian']) < dnum(q['darkLumaMedian']), 'DEGRADED',
      'lumaMedian ${m['lumaMedian']} vs ${q['darkLumaMedian']}');
  check('bright', dnum(m['lumaMedian']) > dnum(q['brightLumaMedian']), 'DEGRADED',
      'lumaMedian ${m['lumaMedian']} vs ${q['brightLumaMedian']}');
  check('low_contrast', dnum(m['contrastP95P5']) < dnum(q['lowContrastRange']), 'DEGRADED',
      'contrastP95P5 ${m['contrastP95P5']} vs ${q['lowContrastRange']}');
  check('white_clip', dnum(m['whiteClipRatio']) > dnum(q['mildWhiteClipRatio']), 'DEGRADED',
      'whiteClipRatio ${m['whiteClipRatio']} vs ${q['mildWhiteClipRatio']}');
  check('black_clip', dnum(m['blackClipRatio']) > dnum(q['mildBlackClipRatio']), 'DEGRADED',
      'blackClipRatio ${m['blackClipRatio']} vs ${q['mildBlackClipRatio']}');

  final status = insufficient.isNotEmpty
      ? kQualityInsufficient
      : (degraded.isNotEmpty ? kQualityDegraded : kQualityAcceptable);
  final warnings = [
    for (final c in checks)
      if (c['failed'] == true) '${c['severity']}:${c['name']}'
  ];
  final notes = <String>[];
  if (dnum(m['redFraction']) < 0.002) {
    notes.add('no_red_pixels_detected (decimal band may be absent or low-saturation)');
  }
  return {
    'status': status,
    'metrics': m,
    'warnings': warnings,
    'notes': notes,
    'checks': checks,
    'thresholdsVersion': q['thresholdsVersion'],
  };
}

Map<String, dynamic> invalidImageAssessment(String reason, Map<String, dynamic> cfg) {
  final q = asDynMap(cfg['quality']);
  return {
    'status': kQualityInvalid,
    'metrics': null,
    'warnings': ['decode_failed:$reason'],
    'checks': [
      {'name': 'decode', 'passed': false, 'detail': reason}
    ],
    'thresholdsVersion': q['thresholdsVersion'],
  };
}

Map<String, dynamic> planEnhancement(Map<String, dynamic> assessment, Map<String, dynamic> cfg) {
  final e = asDynMap(cfg['enhancement']);
  final warnings = (assessment['warnings'] as List? ?? const []).map((x) => x.toString()).toSet();
  final ops = <Map<String, dynamic>>[];
  final reasons = <String>[];
  if (assessment['status'] != kQualityDegraded) {
    reasons.add('status_${sstr(assessment['status']).toLowerCase()}_no_enhancement');
  } else {
    if (warnings.contains('DEGRADED:bright') || warnings.contains('DEGRADED:white_clip')) {
      ops.add({
        'name': 'gamma',
        'params': {'gamma': e['gammaDarken']},
        'reason': 'bright_or_white_clip',
      });
    } else if (warnings.contains('DEGRADED:dark')) {
      ops.add({
        'name': 'gamma',
        'params': {'gamma': e['gammaBrighten']},
        'reason': 'dark',
      });
    }
    if (warnings.contains('DEGRADED:low_contrast') && ops.isEmpty) {
      ops.add({
        'name': 'clahe_lab',
        'params': {'clipLimit': e['claheClipLimit'], 'tileGridSize': e['claheTileGrid']},
        'reason': 'low_contrast',
      });
    }
    if (warnings.contains('DEGRADED:soft')) {
      ops.add({
        'name': 'unsharp_mask',
        'params': {'sigma': e['unsharpSigma'], 'amount': e['unsharpAmount']},
        'reason': 'soft',
      });
    }
  }
  return {
    'route': ops.isEmpty ? 'identity' : ops.map((o) => o['name']).join('+'),
    'operations': ops,
    'reasons': reasons,
    'noEnhancement': ops.isEmpty,
    'preservesColor': true,
    'preservesRedChannel': true,
    'geometryChanged': false,
  };
}

BgrImage _gamma(BgrImage img, double gamma) {
  final lut = Uint8List(256);
  for (var i = 0; i < 256; i++) {
    lut[i] = (math.pow(i / 255.0, 1.0 / gamma) * 255.0).round().clamp(0, 255);
  }
  final out = Uint8List(img.bytes.length);
  for (var i = 0; i < out.length; i++) {
    out[i] = lut[img.bytes[i]];
  }
  return BgrImage(img.width, img.height, out);
}

double _srgbToLinear(double c) =>
    c <= 0.04045 ? c / 12.92 : math.pow((c + 0.055) / 1.055, 2.4).toDouble();
double _linearToSrgb(double c) =>
    c <= 0.0031308 ? 12.92 * c : 1.055 * math.pow(c, 1.0 / 2.4) - 0.055;

BgrImage _claheLab(BgrImage img, double clipLimit, int tiles) {
  final n = img.width * img.height;
  final L = Uint8List(n);
  final aCh = Uint8List(n);
  final bCh = Uint8List(n);
  final bytes = img.bytes;
  for (var i = 0, p = 0; i < n; i++, p += 3) {
    final b = _srgbToLinear(bytes[p] / 255.0);
    final g = _srgbToLinear(bytes[p + 1] / 255.0);
    final r = _srgbToLinear(bytes[p + 2] / 255.0);
    var x = 0.4124564 * r + 0.3575761 * g + 0.1804375 * b;
    var y = 0.2126729 * r + 0.7151522 * g + 0.0721750 * b;
    var z = 0.0193339 * r + 0.1191920 * g + 0.9503041 * b;
    x /= 0.95047;
    z /= 1.08883;
    double f(double t) => t > 0.008856 ? math.pow(t, 1.0 / 3.0).toDouble() : 7.787 * t + 16.0 / 116.0;
    final fx = f(x), fy = f(y), fz = f(z);
    final l = 116.0 * fy - 16.0;
    final av = 500.0 * (fx - fy);
    final bv = 200.0 * (fy - fz);
    L[i] = (l * 255.0 / 100.0).round().clamp(0, 255);
    aCh[i] = (av + 128.0).round().clamp(0, 255);
    bCh[i] = (bv + 128.0).round().clamp(0, 255);
  }
  final l2 = claheGray(L, img.width, img.height, clipLimit: clipLimit, tiles: tiles);
  final out = Uint8List(n * 3);
  for (var i = 0, p = 0; i < n; i++, p += 3) {
    final l = l2[i] * 100.0 / 255.0;
    final fy = (l + 16.0) / 116.0;
    final av = aCh[i] - 128.0;
    final bv = bCh[i] - 128.0;
    final fx = fy + av / 500.0;
    final fz = fy - bv / 200.0;
    double finv(double t) {
      final t3 = t * t * t;
      return t3 > 0.008856 ? t3 : (t - 16.0 / 116.0) / 7.787;
    }

    final x = finv(fx) * 0.95047;
    final y = finv(fy);
    final z = finv(fz) * 1.08883;
    var r = 3.2404542 * x - 1.5371385 * y - 0.4985314 * z;
    var g = -0.9692660 * x + 1.8760108 * y + 0.0415560 * z;
    var b = 0.0556434 * x - 0.2040259 * y + 1.0572252 * z;
    out[p] = (_linearToSrgb(b.clamp(0.0, 1.0)) * 255).round().clamp(0, 255);
    out[p + 1] = (_linearToSrgb(g.clamp(0.0, 1.0)) * 255).round().clamp(0, 255);
    out[p + 2] = (_linearToSrgb(r.clamp(0.0, 1.0)) * 255).round().clamp(0, 255);
  }
  return BgrImage(img.width, img.height, out);
}

BgrImage gaussianBlurBgr(BgrImage img, double sigma) {
  final radius = math.max(1, (3.0 * sigma).ceil());
  final k = Float32List(radius * 2 + 1);
  var sum = 0.0;
  for (var i = -radius; i <= radius; i++) {
    final v = math.exp(-(i * i) / (2 * sigma * sigma));
    k[i + radius] = v;
    sum += v;
  }
  for (var i = 0; i < k.length; i++) {
    k[i] /= sum;
  }
  final w = img.width, h = img.height;
  final tmp = Float32List(w * h * 3);
  final bytes = img.bytes;
  for (var y = 0; y < h; y++) {
    for (var x = 0; x < w; x++) {
      for (var c = 0; c < 3; c++) {
        var acc = 0.0;
        for (var d = -radius; d <= radius; d++) {
          final xx = (x + d).clamp(0, w - 1);
          acc += bytes[(y * w + xx) * 3 + c] * k[d + radius];
        }
        tmp[(y * w + x) * 3 + c] = acc;
      }
    }
  }
  final out = Uint8List(w * h * 3);
  for (var y = 0; y < h; y++) {
    for (var x = 0; x < w; x++) {
      for (var c = 0; c < 3; c++) {
        var acc = 0.0;
        for (var d = -radius; d <= radius; d++) {
          final yy = (y + d).clamp(0, h - 1);
          acc += tmp[(yy * w + x) * 3 + c] * k[d + radius];
        }
        out[(y * w + x) * 3 + c] = acc.round().clamp(0, 255);
      }
    }
  }
  return BgrImage(w, h, out);
}

BgrImage _unsharp(BgrImage img, double sigma, double amount) {
  final blurred = gaussianBlurBgr(img, sigma);
  final out = Uint8List(img.bytes.length);
  for (var i = 0; i < out.length; i++) {
    final v = img.bytes[i] * (1.0 + amount) - blurred.bytes[i] * amount;
    out[i] = v.round().clamp(0, 255);
  }
  return BgrImage(img.width, img.height, out);
}

({BgrImage image, Map<String, dynamic> applied}) applyEnhancement(
    BgrImage img, Map<String, dynamic> plan) {
  var out = img.copy();
  final applied = <Map<String, dynamic>>[];
  for (final op in (plan['operations'] as List)) {
    final name = sstr(op['name']);
    final params = asDynMap(op['params']);
    if (name == 'gamma') {
      out = _gamma(out, dnum(params['gamma']));
    } else if (name == 'clahe_lab') {
      out = _claheLab(out, dnum(params['clipLimit']), inum(params['tileGridSize']));
    } else if (name == 'unsharp_mask') {
      out = _unsharp(out, dnum(params['sigma']), dnum(params['amount']));
    } else {
      throw ArgumentError('unsupported enhancement operation: $name');
    }
    applied.add({'name': name, 'params': params});
  }
  return (
    image: out,
    applied: {
      'route': plan['route'],
      'operationsApplied': applied,
      'noEnhancement': plan['noEnhancement'],
      'geometryChanged': false,
      'coordinateMapping': 'identity (photometric ops only)',
      'originalModified': false,
    },
  );
}
