import 'dart:math' as math;
import 'dart:typed_data';

import 'image_utils.dart';

/// Pure-Dart port of the deterministic Phase-3 strip localizer.
/// It detects the red decimal band, generates adjacent dark-band hypotheses,
/// scores them with explicit geometric/contrast/character-like features and
/// returns every box in the caller's (stored ORIGINAL_FRAME) coordinates.
class StripLocalizer {
  static const String version = 'strip-localizer-2026-12-23.1';
  static const String localized = 'LOCALIZED';
  static const String multipleCandidates = 'MULTIPLE_CANDIDATES';
  static const String lowConfidence = 'LOW_CONFIDENCE';
  static const String notFound = 'NOT_FOUND';

  static const Map<String, dynamic> params = {
    'redHsv': {'hueMax': 18, 'hueMin': 155, 'saturationMin': 35, 'valueMin': 25},
    'redRgbDelta': {'rOverG': 15, 'rOverB': 10, 'rMin': 60},
    'redRelaxedRgbDelta': {'rOverG': 10, 'rOverB': 5, 'rMin': 45},
    'morphologyScale': [0.8, 1.0, 1.4],
    'redCloseHeightFactor': 0.012,
    'redCloseWidthFactor': 0.025,
    'redTrimRowMin': 0.35,
    'redTrimColMin': 0.20,
    'minRedWidthFactorOfImage': 0.02,
    'minRedHeightFactorOfImage': 0.012,
    'maxRedAreaFraction': 0.10,
    'minRedAreaFraction': 0.00005,
    'redAspectRange': [0.9, 5.5],
    'darkHeightRatioRange': [0.40, 1.75],
    'darkWidthOverRedRange': [0.70, 3.40],
    'darkVerticalCenterTolerance': 0.32,
    'minVerticalOverlap': 0.60,
    'maxHorizontalGapFactor': 0.45,
    'maxHorizontalOverlapFactor': 1.20,
    'darkTrimRowMin': 0.30,
    'darkTrimColMin': 0.15,
    'darkMinFraction': 0.30,
    'extensionWidthFactors': [1.2, 1.35, 1.5, 1.8, 2.2, 2.6],
    'extensionMinDarkFraction': 0.30,
    'combinedAspectRange': [2.5, 14.0],
    'maxCombinedWidthFractionOfImage': 0.85,
    'maxCombinedHeightFractionOfImage': 0.50,
    'characterHeightRange': [0.20, 0.95],
    'characterAspectMax': 1.15,
    'weightRedFraction': 0.12,
    'weightDarkFraction': 0.12,
    'weightLocalContrast': 0.10,
    'weightCharacterComponents': 0.24,
    'weightAlignment': 0.14,
    'weightHeightRatio': 0.08,
    'weightGap': 0.05,
    'weightCombinedAspect': 0.08,
    'weightWidthRatio': 0.07,
    'extensionPriorPenalty': 0.08,
    'selectThreshold': 0.65,
    'lowConfidenceThreshold': 0.45,
    'multipleCandidateMargin': 0.05,
    'maxCandidates': 12,
    'maxRedRegionsProcessed': 80,
    'maxLocalizationSide': 800,
    'defaultMarginFractionOfHeight': 0.12,
  };

  static double _d(String key) => (params[key] as num).toDouble();
  static int _i(String key) => (params[key] as num).toInt();
  static List<double> _dl(String key) => (params[key] as List).map((e) => (e as num).toDouble()).toList();

  static Map<String, dynamic> localize(BgrImage imgBgr) {
    final h0 = imgBgr.height;
    final w0 = imgBgr.width;
    final maxSide = _i('maxLocalizationSide');
    final scale = math.max(h0, w0) > maxSide ? maxSide / math.max(h0, w0) : 1.0;
    BgrImage work;
    if (scale < 1.0) {
      final ww = math.max(1, (w0 * scale).round());
      final wh = math.max(1, (h0 * scale).round());
      work = resizeBilinear(imgBgr, ww, wh);
    } else {
      work = imgBgr;
    }
    final result = _localizeCore(work);
    final sx = w0 / work.width;
    final sy = h0 / work.height;
    if ((sx - 1.0).abs() > 1e-9 || (sy - 1.0).abs() > 1e-9) {
      for (final cand in (result['candidates'] as List).cast<Map<String, dynamic>>()) {
        _scaleCandidate(cand, sx, sy);
      }
      final selectedId = result['selectedCandidateId'];
      result['selected'] = (result['candidates'] as List)
          .cast<Map<String, dynamic>>()
          .where((c) => c['candidateId'] == selectedId)
          .cast<Map<String, dynamic>?>();
      final list = result['candidates'] as List;
      result['selected'] = list.isEmpty
          ? null
          : list.cast<Map<String, dynamic>>().firstWhere((c) => c['candidateId'] == selectedId,
              orElse: () => list.first as Map<String, dynamic>);
      result['imageSize'] = {'width': w0, 'height': h0};
      result['workingImageSize'] = {'width': work.width, 'height': work.height};
      result['workingScale'] = double.parse(scale.toStringAsFixed(4));
    } else {
      result['imageSize'] = {'width': w0, 'height': h0};
    }
    return result;
  }

  static void _scaleCandidate(Map<String, dynamic> cand, double sx, double sy) {
    for (final key in ['bbox', 'darkBand', 'redBand']) {
      final box = cand[key];
      if (box is Map) {
        cand[key] = _scaleBox(box, sx, sy);
      }
    }
  }

  static Map<String, double> _scaleBox(Map box, double sx, double sy) => {
        'x': _round2((box['x'] as num) * sx),
        'y': _round2((box['y'] as num) * sy),
        'width': _round2((box['width'] as num) * sx),
        'height': _round2((box['height'] as num) * sy),
      };

  static double _round2(num v) => (v.toDouble() * 100).roundToDouble() / 100;

  static Map<String, double> _xywh(num x, num y, num w, num h) =>
      {'x': x.toDouble(), 'y': y.toDouble(), 'width': w.toDouble(), 'height': h.toDouble()};

  static RectI _trimMaskBox(Uint8List mask, int w, int h, int x, int y, int bw, int bh,
      double rowMin, double colMin) {
    final x0 = x.clamp(0, w);
    final y0 = y.clamp(0, h);
    final x1 = (x + bw).clamp(0, w);
    final y1 = (y + bh).clamp(0, h);
    final rw = x1 - x0;
    final rh = y1 - y0;
    if (rw <= 0 || rh <= 0) return RectI(x0, y0, math.max(1, rw), math.max(1, rh));
    final rowCount = Int32List(rh);
    final colCount = Int32List(rw);
    for (var yy = 0; yy < rh; yy++) {
      var base = (y0 + yy) * w + x0;
      for (var xx = 0; xx < rw; xx++, base++) {
        if (mask[base] != 0) {
          rowCount[yy]++;
          colCount[xx]++;
        }
      }
    }
    var r0 = 0, r1 = rh;
    while (r1 - r0 > 4 && rowCount[r0] / rw < rowMin) {
      r0++;
    }
    while (r1 - r0 > 4 && rowCount[r1 - 1] / rw < rowMin) {
      r1--;
    }
    var c0 = 0, c1 = rw;
    while (c1 - c0 > 4 && colCount[c0] / rh < colMin) {
      c0++;
    }
    while (c1 - c0 > 4 && colCount[c1 - 1] / rh < colMin) {
      c1--;
    }
    return RectI(x0 + c0, y0 + r0, math.max(1, c1 - c0), math.max(1, r1 - r0));
  }

  static List<Map<String, dynamic>> _redRegions(BgrImage im) {
    final w = im.width;
    final h = im.height;
    final n = w * h;
    final bytes = im.bytes;
    final strict = Uint8List(n);
    final relaxed = Uint8List(n);
    final d = params['redRgbDelta'] as Map;
    final rd = params['redRelaxedRgbDelta'] as Map;
    final rOverG = (d['rOverG'] as num).toInt();
    final rOverB = (d['rOverB'] as num).toInt();
    final rMin = (d['rMin'] as num).toInt();
    final rrOverG = (rd['rOverG'] as num).toInt();
    final rrOverB = (rd['rOverB'] as num).toInt();
    final rrMin = (rd['rMin'] as num).toInt();
    for (var i = 0, p = 0; i < n; i++, p += 3) {
      final b = bytes[p], g = bytes[p + 1], r = bytes[p + 2];
      if (r > g + rOverG && r > b + rOverB && r > rMin) {
        strict[i] = 1;
      } else if (r > g + rrOverG && r > b + rrOverB && r > rrMin) {
        relaxed[i] = 1;
      }
    }
    final hsv = hsvRedMask(im);
    final mind = math.min(w, h);
    final minW = math.max(20, (_d('minRedWidthFactorOfImage') * w).toInt());
    final minH = math.max(10, (_d('minRedHeightFactorOfImage') * h).toInt());
    final maxArea = _d('maxRedAreaFraction') * w * h;
    final minArea = _d('minRedAreaFraction') * w * h;
    final arRange = _dl('redAspectRange');
    final scales = _dl('morphologyScale');
    final regions = <Map<String, dynamic>>[];
    final sources = [
      ('rgbRedDominance', strict),
      ('rgbRedRelaxed', relaxed),
      ('hsvRedAuxiliary', hsv),
    ];
    for (final (mname, mm) in sources) {
      for (final sc in scales) {
        final kh = math.max(3, (_d('redCloseHeightFactor') * mind * sc).round());
        final kw = math.max(5, (_d('redCloseWidthFactor') * mind * sc).round());
        var mc = closeBinary(mm, w, h, kw, kh);
        mc = openBinary(mc, w, h, 3, 3);
        final comps = connectedComponents(mc, w, h);
        for (final comp in comps) {
          final x = comp.x, y = comp.y, cw = comp.w, ch = comp.h;
          final area = cw * ch;
          if (cw < minW || ch < minH) continue;
          if (area > maxArea || area < minArea) continue;
          final ar = cw / math.max(1, ch);
          if (ar < arRange[0] || ar > arRange[1]) continue;
          final tr = _trimMaskBox(mm, w, h, x, y, cw, ch, _d('redTrimRowMin'), _d('redTrimColMin'));
          if (tr.w < 8 || tr.h < 6) continue;
          regions.add({
            'bbox': tr,
            'maskSource': mname,
            'morphScale': sc,
          });
        }
      }
    }
    regions.sort((a, b) {
      final ra = a['bbox'] as RectI, rb = b['bbox'] as RectI;
      final areaA = ra.w * ra.h, areaB = rb.w * rb.h;
      if (areaA != areaB) return areaB.compareTo(areaA);
      if (ra.x != rb.x) return ra.x.compareTo(rb.x);
      if (ra.y != rb.y) return ra.y.compareTo(rb.y);
      final srcCmp = (a['maskSource'] as String).compareTo(b['maskSource'] as String);
      if (srcCmp != 0) return srcCmp;
      return ( (a['morphScale'] as num).toDouble() ).compareTo( (b['morphScale'] as num).toDouble() );
    });
    final deduped = <Map<String, dynamic>>[];
    for (final region in regions) {
      final rb = region['bbox'] as RectI;
      final rbox = _xywh(rb.x, rb.y, rb.w, rb.h);
      var duplicate = false;
      for (final kept in deduped) {
        final kb = kept['bbox'] as RectI;
        if (iouXywh(rbox, _xywh(kb.x, kb.y, kb.w, kb.h)) >= 0.85) {
          duplicate = true;
          break;
        }
      }
      if (!duplicate) deduped.add(region);
      if (deduped.length >= _i('maxRedRegionsProcessed')) break;
    }
    return deduped;
  }

  static List<Map<String, dynamic>> _darkContourCandidates(
      Uint8List gray, int imgW, int imgH, int rx, int ry, int rw, int rh, String side) {
    final out = <Map<String, dynamic>>[];
    int sx0, sx1;
    if (side == 'left') {
      sx0 = math.max(0, (rx - 3.2 * rw).toInt());
      sx1 = math.min(imgW, (rx + 0.15 * rw).toInt());
    } else {
      sx0 = math.max(0, (rx + 0.85 * rw).toInt());
      sx1 = math.min(imgW, (rx + rw + 3.2 * rw).toInt());
    }
    final sy0 = math.max(0, (ry - 0.35 * rh).toInt());
    final sy1 = math.min(imgH, (ry + 1.35 * rh).toInt());
    if (sx1 - sx0 < 8 || sy1 - sy0 < 8) return out;
    final rwRoi = sx1 - sx0;
    final rhRoi = sy1 - sy0;
    final p75 = percentileOfRegion(gray, imgW, imgH, sx0, sy0, sx1, sy1, 75);
    final thr = math.min(112.0, math.max(32.0, 0.72 * p75));
    final dm = Uint8List(rwRoi * rhRoi);
    for (var y = 0; y < rhRoi; y++) {
      var src = (sy0 + y) * imgW + sx0;
      var dst = y * rwRoi;
      for (var x = 0; x < rwRoi; x++, src++, dst++) {
        if (gray[src] < thr) dm[dst] = 1;
      }
    }
    final kh = math.max(3, (0.15 * rh).round());
    final kw = math.max(3, (0.18 * rh).round());
    var dcl = closeBinary(dm, rwRoi, rhRoi, kw, kh);
    dcl = openBinary(dcl, rwRoi, rhRoi, 3, 3);
    final comps = connectedComponents(dcl, rwRoi, rhRoi);
    final widthRange = _dl('darkWidthOverRedRange');
    final heightRange = _dl('darkHeightRatioRange');
    for (final comp in comps) {
      var dx = comp.x + sx0;
      var dy = comp.y + sy0;
      var dw = comp.w;
      var dh = comp.h;
      if (dw < widthRange[0] * rw || dw > widthRange[1] * rw) continue;
      final hratio = dh / math.max(1, rh);
      if (hratio < heightRange[0] || hratio > heightRange[1]) continue;
      final cyR = ry + rh / 2;
      var cyD = dy + dh / 2;
      if ((cyR - cyD).abs() > _d('darkVerticalCenterTolerance') * math.max(rh, dh)) continue;
      var vov = math.max(0, math.min(ry + rh, dy + dh) - math.max(ry, dy)) / math.min(rh, dh);
      if (vov < _d('minVerticalOverlap')) continue;
      var gap = side == 'left' ? rx - (dx + dw) : dx - (rx + rw);
      if (gap > _d('maxHorizontalGapFactor') * math.max(rh, dh)) continue;
      final tr = _trimMaskBox(dm, rwRoi, rhRoi, dx - sx0, dy - sy0, dw, dh,
          _d('darkTrimRowMin'), _d('darkTrimColMin'));
      dx = tr.x + sx0;
      dy = tr.y + sy0;
      dw = tr.w;
      dh = tr.h;
      var darkCount = 0;
      for (var y = dy; y < dy + dh; y++) {
        var idx = y * imgW + dx;
        for (var x = 0; x < dw; x++, idx++) {
          if (gray[idx] < thr) darkCount++;
        }
      }
      final darkFrac = darkCount / math.max(1, dw * dh);
      if (darkFrac < _d('darkMinFraction')) continue;
      cyD = dy + dh / 2;
      if ((cyR - cyD).abs() > _d('darkVerticalCenterTolerance') * math.max(rh, dh)) continue;
      vov = math.max(0, math.min(ry + rh, dy + dh) - math.max(ry, dy)) / math.min(rh, dh);
      if (vov < _d('minVerticalOverlap')) continue;
      gap = side == 'left' ? rx - (dx + dw) : dx - (rx + rw);
      if (gap > _d('maxHorizontalGapFactor') * math.max(rh, dh) ||
          gap < -_d('maxHorizontalOverlapFactor') * rw) {
        continue;
      }
      out.add({
        'side': side,
        'method': 'darkContour',
        'bbox': RectI(dx, dy, dw, dh),
        'thr': thr,
        'darkFrac': darkFrac,
        'gap': gap,
        'vov': vov,
      });
    }
    return out;
  }

  static List<Map<String, dynamic>> _darkProjectionCandidates(
      Uint8List gray, int imgW, int imgH, int rx, int ry, int rw, int rh, String side) {
    final out = <Map<String, dynamic>>[];
    int sx0, sx1;
    if (side == 'left') {
      sx0 = math.max(0, (rx - 3.2 * rw).toInt());
      sx1 = math.min(imgW, (rx + 0.15 * rw).toInt());
    } else {
      sx0 = math.max(0, (rx + 0.85 * rw).toInt());
      sx1 = math.min(imgW, (rx + rw + 3.2 * rw).toInt());
    }
    final y0 = math.max(0, (ry - 0.15 * rh).toInt());
    final y1 = math.min(imgH, (ry + 1.15 * rh).toInt());
    if (sx1 - sx0 < 8 || y1 - y0 < 8) return out;
    final rwRoi = sx1 - sx0;
    final rhRoi = y1 - y0;
    final p75 = percentileOfRegion(gray, imgW, imgH, sx0, y0, sx1, y1, 75);
    final thr = math.min(112.0, math.max(32.0, 0.72 * p75));
    final colDark = Float64List(rwRoi);
    for (var x = 0; x < rwRoi; x++) {
      var count = 0;
      var idx = y0 * imgW + sx0 + x;
      for (var y = 0; y < rhRoi; y++, idx += imgW) {
        if (gray[idx] < thr) count++;
      }
      colDark[x] = count / rhRoi;
    }
    final ker = math.max(3, (0.25 * rh).round());
    final colS = Float64List(rwRoi);
    for (var i = 0; i < rwRoi; i++) {
      var sum = 0.0;
      for (var j = 0; j < ker; j++) {
        final idx = i + j - ker ~/ 2;
        if (idx >= 0 && idx < rwRoi) sum += colDark[idx];
      }
      colS[i] = sum / ker;
    }
    final good = List<bool>.generate(rwRoi, (i) => colS[i] >= 0.42);
    final runs = <List<int>>[];
    int? start;
    for (var i = 0; i < rwRoi; i++) {
      if (good[i] && start == null) start = i;
      if ((!good[i] || i == rwRoi - 1) && start != null) {
        final end = !good[i] ? i : i + 1;
        if (end - start >= math.max(8, 0.7 * rw)) runs.add([start, end]);
        start = null;
      }
    }
    final widthRange = _dl('darkWidthOverRedRange');
    final heightRange = _dl('darkHeightRatioRange');
    for (final run in runs) {
      final s0 = run[0], s1 = run[1];
      var dx = sx0 + s0;
      var dw = s1 - s0;
      if (dw > widthRange[1] * rw) continue;
      final subH = y1 - y0;
      final subRoi = Uint8List(dw * subH);
      for (var y = 0; y < subH; y++) {
        var src = (y0 + y) * imgW + dx;
        var dst = y * dw;
        for (var x = 0; x < dw; x++, src++, dst++) {
          subRoi[dst] = gray[src];
        }
      }
      final rows = <int>[];
      for (var y = 0; y < subH; y++) {
        var count = 0;
        var idx = y * dw;
        for (var x = 0; x < dw; x++, idx++) {
          if (subRoi[idx] < thr) count++;
        }
        if (count / dw >= 0.35) rows.add(y);
      }
      if (rows.isEmpty) continue;
      var dy = y0 + rows.first;
      var dh = rows.last - rows.first + 1;
      final dmasksub = Uint8List(dw * subH);
      for (var i = 0; i < dmasksub.length; i++) {
        if (subRoi[i] < thr) dmasksub[i] = 1;
      }
      final tr = _trimMaskBox(dmasksub, dw, subH, 0, 0, dw, subH, _d('darkTrimRowMin'), _d('darkTrimColMin'));
      dx = dx + tr.x;
      dy = y0 + tr.y;
      dw = tr.w;
      dh = tr.h;
      final hratio = dh / math.max(1, rh);
      if (hratio < heightRange[0] || hratio > heightRange[1]) continue;
      final cyR = ry + rh / 2;
      final cyD = dy + dh / 2;
      if ((cyR - cyD).abs() > _d('darkVerticalCenterTolerance') * math.max(rh, dh)) continue;
      var vov = math.max(0, math.min(ry + rh, dy + dh) - math.max(ry, dy)) / math.min(rh, dh);
      if (vov < _d('minVerticalOverlap')) continue;
      var gap = side == 'left' ? rx - (dx + dw) : dx - (rx + rw);
      if (gap > _d('maxHorizontalGapFactor') * math.max(rh, dh) ||
          gap < -_d('maxHorizontalOverlapFactor') * rw) {
        continue;
      }
      var darkCount = 0;
      for (var y = dy; y < dy + dh; y++) {
        var idx = y * imgW + dx;
        for (var x = 0; x < dw; x++, idx++) {
          if (gray[idx] < thr) darkCount++;
        }
      }
      final darkFrac = darkCount / math.max(1, dw * dh);
      if (darkFrac < _d('darkMinFraction')) continue;
      out.add({
        'side': side,
        'method': 'darkProjection',
        'bbox': RectI(dx, dy, dw, dh),
        'thr': thr,
        'darkFrac': darkFrac,
        'gap': gap,
        'vov': vov,
      });
    }
    return out;
  }

  static List<Map<String, dynamic>> _darkCandidates(
      Uint8List gray, int imgW, int imgH, int rx, int ry, int rw, int rh) {
    final out = <Map<String, dynamic>>[];
    for (final side in ['left', 'right']) {
      out.addAll(_darkContourCandidates(gray, imgW, imgH, rx, ry, rw, rh, side));
      out.addAll(_darkProjectionCandidates(gray, imgW, imgH, rx, ry, rw, rh, side));
    }
    return out;
  }

  static List<Map<String, dynamic>> _extensionCandidates(
      Uint8List gray, int imgW, int imgH, int rx, int ry, int rw, int rh) {
    final out = <Map<String, dynamic>>[];
    for (final side in ['left', 'right']) {
      for (final factor in _dl('extensionWidthFactors')) {
        var dw = math.max(8, (factor * rw).round());
        var dx = side == 'left' ? rx - dw : rx + rw;
        dx = math.max(0, dx);
        final dy = math.max(0, ry);
        final dh = math.min(imgH - dy, rh);
        dw = math.min(imgW - dx, dw);
        if (dx < 0 || dw < 8 || dh < 8) continue;
        final sub = Uint8List(dw * dh);
        for (var y = 0; y < dh; y++) {
          var src = (dy + y) * imgW + dx;
          var dst = y * dw;
          for (var x = 0; x < dw; x++, src++, dst++) {
            sub[dst] = gray[src];
          }
        }
        final p80 = u8Percentile(sub, 80);
        final thr = math.min(115.0, math.max(35.0, 0.75 * p80));
        var darkCount = 0;
        for (final v in sub) {
          if (v < thr) darkCount++;
        }
        final darkFrac = darkCount / math.max(1, dw * dh);
        if (darkFrac < _d('extensionMinDarkFraction')) continue;
        out.add({
          'side': side,
          'method': 'redAnchoredExtension',
          'bbox': RectI(dx, dy, dw, dh),
          'thr': thr,
          'darkFrac': darkFrac,
          'gap': 0.0,
          'vov': 1.0,
          'widthFactor': factor,
        });
      }
    }
    return out;
  }

  static List<RectI> _characterComponents(Uint8List gray, int imgW, int x, int y, int bw, int bh) {
    if (bw < 4 || bh < 4) return const [];
    final n = bw * bh;
    final sub = Uint8List(n);
    for (var yy = 0; yy < bh; yy++) {
      var src = (y + yy) * imgW + x;
      var dst = yy * bw;
      for (var xx = 0; xx < bw; xx++, src++, dst++) {
        sub[dst] = gray[src];
      }
    }
    final radius = math.max(1, (0.18 * bh).round());
    final blur = boxBlurGray(sub, bw, bh, radius);
    final res = List<double>.generate(n, (i) => sub[i] - blur[i].toDouble());
    final sorted = List<double>.from(res)..sort();
    double pct(double p) {
      if (sorted.isEmpty) return 0;
      final rank = (p / 100.0) * (sorted.length - 1);
      final lo = rank.floor(), hi = rank.ceil();
      return sorted[lo] + (sorted[hi] - sorted[lo]) * (rank - lo);
    }

    final p5 = pct(5), p95 = pct(95);
    final rng = math.max(6.0, p95 - p5);
    final thr = math.max(5.0, 0.30 * rng);
    final m = Uint8List(n);
    for (var i = 0; i < n; i++) {
      if (res[i] > thr) m[i] = 1;
    }
    final kh = math.max(2, (0.05 * bh).round());
    final kw = math.max(1, (0.03 * bw).round());
    final closed = closeBinary(m, bw, bh, kw, kh);
    final comps = connectedComponents(closed, bw, bh);
    final hRange = _dl('characterHeightRange');
    final maxAspect = _d('characterAspectMax');
    final out = <RectI>[];
    for (final c in comps) {
      if (c.h < hRange[0] * bh || c.h > hRange[1] * bh) continue;
      if (c.w < math.max(2, 0.025 * bw) || c.w > 0.35 * bw) continue;
      if (c.w / math.max(1, c.h) > maxAspect) continue;
      out.add(c);
    }
    return out;
  }

  static double _ringMedian(Uint8List gray, int imgW, int imgH, int x0, int y0, int x1, int y1, int pad) {
    final ax0 = math.max(0, x0 - pad), ay0 = math.max(0, y0 - pad);
    final ax1 = math.min(imgW, x1 + pad), ay1 = math.min(imgH, y1 + pad);
    final hist = List<int>.filled(256, 0);
    var count = 0;
    for (var y = ay0; y < ay1; y++) {
      final inInnerY = y >= y0 && y < y1;
      var idx = y * imgW + ax0;
      for (var x = ax0; x < ax1; x++, idx++) {
        if (inInnerY && x >= x0 && x < x1) continue;
        hist[gray[idx]]++;
        count++;
      }
    }
    if (count == 0) return 0;
    final rank = 0.5 * (count - 1);
    final lo = rank.floor(), hi = rank.ceil();
    int? loVal, hiVal;
    var seen = 0;
    for (var v = 0; v < 256; v++) {
      seen += hist[v];
      if (loVal == null && seen > lo) loVal = v;
      if (hiVal == null && seen > hi) {
        hiVal = v;
        break;
      }
    }
    loVal ??= 0;
    hiVal ??= loVal;
    return loVal + (hiVal - loVal) * (rank - lo);
  }

  static Map<String, dynamic>? _scoreCandidate(
      BgrImage im, Uint8List gray, RectI red, Map<String, dynamic> dark, Map<String, List<RectI>> charCache) {
    final imgW = im.width, imgH = im.height;
    final rx = red.x, ry = red.y, rw = red.w, rh = red.h;
    final db = dark['bbox'] as RectI;
    final dx = db.x, dy = db.y, dw = db.w, dh = db.h;
    if (rw < 4 || rh < 4 || dw < 4 || dh < 4) return null;
    final x0 = math.min(rx, dx), x1 = math.max(rx + rw, dx + dw);
    final y0 = dy, y1 = dy + dh;
    final w = x1 - x0, h = y1 - y0;
    final ar = w / math.max(1, h);
    final arRange = _dl('combinedAspectRange');
    if (ar < arRange[0] || ar > arRange[1]) return null;
    if (w > _d('maxCombinedWidthFractionOfImage') * imgW ||
        h > _d('maxCombinedHeightFractionOfImage') * imgH) {
      return null;
    }
    final bytes = im.bytes;
    var redCount = 0;
    for (var yy = ry; yy < ry + rh; yy++) {
      var idx = (yy * imgW + rx) * 3;
      for (var xx = 0; xx < rw; xx++, idx += 3) {
        final b = bytes[idx], g = bytes[idx + 1], r = bytes[idx + 2];
        if (r > g + 15 && r > b + 10 && r > 60) redCount++;
      }
    }
    final redFrac = redCount / math.max(1, rw * rh);
    final darkFrac = ( (dark['darkFrac'] as num).toDouble() );
    final dkey = '$dx,$dy,$dw,$dh';
    final rkey = '$rx,$ry,$rw,$rh';
    final dcomps = charCache.putIfAbsent(dkey, () => _characterComponents(gray, imgW, dx, dy, dw, dh));
    final rcomps = charCache.putIfAbsent(rkey, () => _characterComponents(gray, imgW, rx, ry, rw, rh));
    final nDigits = dcomps.length + rcomps.length;
    final heights = <int>[...dcomps.map((c) => c.h), ...rcomps.map((c) => c.h)];
    final hMean = heights.isEmpty ? 0.0 : heights.reduce((a, b) => a + b) / heights.length;
    double hCv = 1.0;
    if (hMean > 0) {
      final variance = heights.map((v) => (v - hMean) * (v - hMean)).reduce((a, b) => a + b) / heights.length;
      hCv = math.sqrt(variance) / hMean;
    }
    double xSpread = 0.0;
    if (nDigits > 0) {
      double spreadOf(List<RectI> comps, int bandW) {
        if (comps.isEmpty) return 0.0;
        var lo = comps.first.x, hi = comps.first.x + comps.first.w;
        for (final c in comps) {
          if (c.x < lo) lo = c.x;
          if (c.x + c.w > hi) hi = c.x + c.w;
        }
        return (hi - lo) / math.max(1, bandW);
      }

      xSpread = math.max(spreadOf(dcomps, dw), spreadOf(rcomps, rw));
    }
    final hRatio = dh / math.max(1, rh);
    final cyDiff = ((ry + rh / 2) - (dy + dh / 2)).abs() / math.max(rh, dh);
    final vov = ( (dark['vov'] as num).toDouble() );
    final gap = ( (dark['gap'] as num).toDouble() );
    final pad = (0.8 * math.max(h, dh)).toInt();
    final ringMed = _ringMedian(gray, imgW, imgH, x0, y0, x1, y1, pad);
    final bandMed = medianOfRegion(gray, imgW, imgH, dx, dy, dx + dw, dy + dh);
    final contrast = (ringMed - bandMed) / 255.0;

    final sRed = math.min(1.0, redFrac / 0.28);
    final sDark = math.min(1.0, math.max(0.0, (darkFrac - 0.25) / 0.55));
    final sContrast = math.min(1.0, math.max(0.0, contrast / 0.25));
    final sDigits = math.min(1.0, nDigits / 4.0) *
        (1.0 - math.min(0.5, hCv)) *
        (0.5 + 0.5 * math.min(1.0, xSpread / 0.6));
    final sAlign = math.max(0.0, 1.0 - cyDiff / 0.35) * math.max(0.0, math.min(1.0, vov / 0.8));
    final sHRatio = math.max(0.0, 1.0 - (math.log(math.max(1e-3, hRatio)).abs()) / 0.45);
    final sGap = math.max(0.0, 1.0 - math.max(0.0, gap) / (0.5 * math.max(rh, dh)));
    final sAspect = math.max(0.0, 1.0 - (math.log(math.max(1e-3, ar / 6.0))).abs() / 0.8);
    final sWRatio = math.max(0.0, 1.0 - (math.log(math.max(1e-3, (dw / math.max(1, rw)) / 1.65))).abs() / 0.6);
    final contributions = <String, double>{
      'redFraction': _round2(_d('weightRedFraction') * sRed),
      'darkFraction': _round2(_d('weightDarkFraction') * sDark),
      'localContrast': _round2(_d('weightLocalContrast') * sContrast),
      'characterComponents': _round2(_d('weightCharacterComponents') * sDigits),
      'alignment': _round2(_d('weightAlignment') * sAlign),
      'heightRatio': _round2(_d('weightHeightRatio') * sHRatio),
      'gap': _round2(_d('weightGap') * sGap),
      'combinedAspect': _round2(_d('weightCombinedAspect') * sAspect),
      'widthRatio': _round2(_d('weightWidthRatio') * sWRatio),
    };
    var total = contributions.values.fold(0.0, (a, b) => a + b);
    if (dark['method'] == 'redAnchoredExtension') {
      contributions['extensionPrior'] = -_d('extensionPriorPenalty');
      total += contributions['extensionPrior']!;
    }
    if (total < 0) return null;
    return {
      'score': _round2(math.min(1.0, total)),
      'bbox': _xywh(x0, y0, w, h),
      'redBand': _xywh(rx, ry, rw, rh),
      'darkBand': _xywh(dx, dy, dw, dh),
      'method': dark['method'],
      'side': dark['side'],
      'maskSource': null,
      'features': {
        'redFraction': _round3(redFrac),
        'darkFraction': _round3(darkFrac),
        'localContrast': _round3(contrast),
        'characterComponents': nDigits,
        'characterComponentsDark': dcomps.length,
        'characterComponentsRed': rcomps.length,
        'characterHeightCv': _round3(hCv),
        'characterSpread': _round3(xSpread),
        'combinedAspect': _round2(ar),
        'heightRatio': _round3(hRatio),
        'verticalCenterDiff': _round3(cyDiff),
        'verticalOverlap': _round3(vov),
        'gapOverHeight': _round3(gap / math.max(1, math.max(rh, dh))),
        'relativeArea': double.parse(((w * h) / (imgW * imgH)).toStringAsFixed(4)),
        'redAspect': _round2(rw / math.max(1, rh)),
        'darkWidthOverRed': _round2(dw / math.max(1, rw)),
      },
      'subscores': {
        'red': _round3(sRed),
        'dark': _round3(sDark),
        'contrast': _round3(sContrast),
        'characters': _round3(sDigits),
        'align': _round3(sAlign),
        'heightRatio': _round3(sHRatio),
        'gap': _round3(sGap),
        'aspect': _round3(sAspect),
        'widthRatio': _round3(sWRatio),
      },
      'widthFactor': dark['widthFactor'],
    };
  }

  static double _round3(num v) => (v.toDouble() * 1000).roundToDouble() / 1000;

  static Map<String, dynamic> _localizeCore(BgrImage im) {
    final imgW = im.width, imgH = im.height;
    final gray = im.toGray();
    final redRegions = _redRegions(im);
    final rawCandidates = <Map<String, dynamic>>[];
    final charCache = <String, List<RectI>>{};
    for (final red in redRegions) {
      final rb = red['bbox'] as RectI;
      final dks = _darkCandidates(gray, imgW, imgH, rb.x, rb.y, rb.w, rb.h);
      final ext = _extensionCandidates(gray, imgW, imgH, rb.x, rb.y, rb.w, rb.h);
      final uniqueDark = <Map<String, dynamic>>[];
      for (final dk in [...dks, ...ext]) {
        final box = dk['bbox'] as RectI;
        final dbox = _xywh(box.x, box.y, box.w, box.h);
        var dup = false;
        for (final kept in uniqueDark) {
          final kb = kept['bbox'] as RectI;
          if (iouXywh(dbox, _xywh(kb.x, kb.y, kb.w, kb.h)) >= 0.92) {
            dup = true;
            break;
          }
        }
        if (!dup) uniqueDark.add(dk);
      }
      for (final dk in uniqueDark) {
        final scored = _scoreCandidate(im, gray, rb, dk, charCache);
        if (scored == null) continue;
        scored['maskSource'] = red['maskSource'];
        scored['redMorphScale'] = red['morphScale'];
        scored['widthFactor'] = dk['widthFactor'];
        rawCandidates.add(scored);
      }
    }
    rawCandidates.sort((a, b) {
      final sa = ( (a['score'] as num).toDouble() ), sb = ( (b['score'] as num).toDouble() );
      if (sa != sb) return sb.compareTo(sa);
      final ba = a['bbox'] as Map, bb = b['bbox'] as Map;
      final yc = (ba['y'] as num).compareTo(bb['y'] as num);
      if (yc != 0) return yc;
      final xc = (ba['x'] as num).compareTo(bb['x'] as num);
      if (xc != 0) return xc;
      final mc = (a['method'] as String).compareTo(b['method'] as String);
      if (mc != 0) return mc;
      return (a['side'] as String).compareTo(b['side'] as String);
    });
    final deduped = <Map<String, dynamic>>[];
    for (final cand in rawCandidates) {
      final cb = cand['bbox'] as Map<String, dynamic>;
      var duplicate = false;
      for (final kept in deduped) {
        if (iouXywh(cb, kept['bbox'] as Map<String, dynamic>) > 0.75) {
          duplicate = true;
          break;
        }
      }
      if (!duplicate) deduped.add(cand);
      if (deduped.length >= _i('maxCandidates') * 2) break;
    }
    final candidates = <Map<String, dynamic>>[];
    final maxCandidates = _i('maxCandidates');
    for (var idx = 0; idx < deduped.length && idx < maxCandidates; idx++) {
      final c = Map<String, dynamic>.from(deduped[idx]);
      c['candidateId'] = 'loc-c${idx.toString().padLeft(2, '0')}';
      candidates.add(c);
    }
    Map<String, dynamic>? selected = candidates.isNotEmpty ? candidates.first : null;
    Map<String, dynamic>? runnerNonOverlap;
    if (selected != null) {
      final sb = selected['bbox'] as Map<String, dynamic>;
      for (final cand in candidates.skip(1)) {
        if (iouXywh(cand['bbox'] as Map<String, dynamic>, sb) < 0.30) {
          runnerNonOverlap = cand;
          break;
        }
      }
    }
    final margin = selected != null
        ? (runnerNonOverlap != null
            ? (selected['score'] as num).toDouble() - (runnerNonOverlap['score'] as num).toDouble()
            : (selected['score'] as num).toDouble())
        : 0.0;
    String status;
    double confidence;
    if (selected == null) {
      status = notFound;
      confidence = 0.0;
    } else {
      final topScore = (selected['score'] as num).toDouble();
      final selThreshold = _d('selectThreshold');
      final lowThreshold = _d('lowConfidenceThreshold');
      if (topScore < lowThreshold) {
        status = lowConfidence;
      } else if (topScore < selThreshold) {
        status = lowConfidence;
      } else if (runnerNonOverlap != null &&
          (topScore - (runnerNonOverlap['score'] as num).toDouble()) < _d('multipleCandidateMargin')) {
        status = multipleCandidates;
      } else {
        status = localized;
      }
      final scoreConf =
          math.min(1.0, math.max(0.0, (topScore - lowThreshold) / math.max(1e-6, selThreshold - lowThreshold + 0.35)));
      final marginConf = math.min(1.0, math.max(0.0, margin / 0.15));
      confidence = _round4(0.65 * scoreConf + 0.35 * marginConf);
      if (status == multipleCandidates) {
        confidence = _round4(confidence * 0.75);
      } else if (status == lowConfidence) {
        confidence = _round4(confidence * 0.6);
      }
    }
    var geometryScore = 0.0;
    if (selected != null) {
      final sub = selected['subscores'] as Map<String, dynamic>;
      geometryScore = _round4((( (sub['align'] as num).toDouble() ) + ( (sub['heightRatio'] as num).toDouble() ) + ( (sub['aspect'] as num).toDouble() )) / 3.0);
    }
    return {
      'localizationVersion': version,
      'status': status,
      'confidence': confidence,
      'confidenceType': 'heuristic_not_calibrated',
      'selectedCandidateId': selected?['candidateId'],
      'selected': selected,
      'geometryScore': geometryScore,
      'candidates': candidates,
      'candidateCount': rawCandidates.length,
      'dedupedCandidateCount': deduped.length,
      'scoreMarginToNonOverlappingRunnerUp': _round4(margin),
      'deterministic': true,
      'groundTruthUsed': false,
    };
  }

  static double _round4(num v) => (v.toDouble() * 10000).roundToDouble() / 10000;
}
