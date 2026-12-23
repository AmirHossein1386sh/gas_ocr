// Port of ocr_first/recovery.py + ocr_first/serial_v3.py.
// Pure Dart: no ground truth, stored frame never modified.
import 'dart:math' as math;
import 'dart:typed_data';

import 'common.dart';
import 'image_utils.dart';
import 'text_candidates.dart';

typedef CropRecognizer = Future<({String text, double confidence})> Function(BgrImage crop);

const String kBandInteger = 'integer';
const String kBandDecimal = 'decimal';
const String kBandCombinedNarrow = 'combinedNarrow';
const String kBandCombinedWide = 'combinedWide';
const String kPairSep = '\u0001';

String encodePair(String i, String d) => '$i$kPairSep$d';
(String, String) decodePair(String key) {
  final idx = key.indexOf(kPairSep);
  return (key.substring(0, idx), key.substring(idx + 1));
}

Map<String, dynamic> _clampRect(num x0, num y0, num x1, num y1, int width, int height) {
  final ix0 = math.max(0, math.min(width, x0.round()));
  final iy0 = math.max(0, math.min(height, y0.round()));
  final ix1 = math.max(ix0, math.min(width, x1.round()));
  final iy1 = math.max(iy0, math.min(height, y1.round()));
  return {'x': ix0, 'y': iy0, 'width': ix1 - ix0, 'height': iy1 - iy0};
}

Map<String, double> mapXywhToOriginal(Map box, int rotation, int width, int height) {
  var x = dnum(box['x']);
  var y = dnum(box['y']);
  final w = dnum(box['width']);
  final h = dnum(box['height']);
  if (rotation == 180) {
    x = width - (x + w);
    y = height - (y + h);
  } else if (rotation != 0) {
    throw ArgumentError('unsupported rotation hypothesis: $rotation');
  }
  return {
    'x': roundN(x, 2),
    'y': roundN(y, 2),
    'width': roundN(w, 2),
    'height': roundN(h, 2),
  };
}

Map<String, dynamic>? bandGeometry(Map<String, dynamic>? selected, List<int> imageSize) {
  final W = imageSize[0];
  if (selected == null) return null;
  final db = selected['darkBand'];
  final rb = selected['redBand'];
  if (db is! Map || rb is! Map) {
    final bbox = boxFromList(selected['bbox']);
    if (bbox == null) return null;
    return {
      'side': selected['side'] ?? 'left',
      'intBand': Map<String, double>.from(bbox),
      'decBand': {
        'x': bbox['x']! + bbox['width']! * 0.65,
        'y': bbox['y']!,
        'width': bbox['width']! * 0.35,
        'height': bbox['height']!,
      },
      'combinedBand': Map<String, double>.from(bbox),
      'decimalFraction': 0.30,
      'geometryOrigin': 'bbox_fallback',
    };
  }
  final side = sstr(selected['side'], 'left');
  var dx = dnum(db['x']), dy = dnum(db['y']), dw = dnum(db['width']), dh = dnum(db['height']);
  final rx = dnum(rb['x']), ry = dnum(rb['y']), rw = dnum(rb['width']), rh = dnum(rb['height']);
  double ix0, ix1, dx0, dx1;
  if (side == 'left') {
    ix0 = dx;
    ix1 = rx > dx ? math.min(dx + dw, rx) : dx + dw;
    dx0 = rx;
    dx1 = rx + rw;
  } else {
    ix0 = dx;
    ix1 = dx + dw;
    dx0 = rx;
    dx1 = dx > rx ? math.min(rx + rw, dx) : rx + rw;
  }
  if (ix1 - ix0 < 4) {
    ix0 = dx;
    ix1 = dx + dw;
  }
  if (dx1 - dx0 < 4) {
    dx0 = rx;
    dx1 = rx + rw;
  }
  final iy0 = dy, iy1 = dy + dh;
  final dy0 = ry, dy1 = ry + rh;
  final y0 = math.max(iy0, dy0), y1 = math.min(iy1, dy1);
  List<double> intY, decY;
  String verticalSource;
  if ((y1 - y0) >= 0.40 * math.min(dh, rh) && y1 > y0) {
    intY = [y0, y1];
    decY = [y0, y1];
    verticalSource = 'shared';
  } else {
    intY = [iy0, iy1];
    decY = [dy0, dy1];
    verticalSource = 'separate';
  }
  final ix0c = math.max(0.0, ix0), ix1c = math.min(W.toDouble(), ix1);
  final dx0c = math.max(0.0, dx0), dx1c = math.min(W.toDouble(), dx1);
  final combinedX0 = math.min(ix0c, dx0c), combinedX1 = math.max(ix1c, dx1c);
  final combinedY0 = math.min(intY[0], decY[0]), combinedY1 = math.max(intY[1], decY[1]);
  final totalSpan = math.max(1.0, combinedX1 - combinedX0);
  var decimalFraction = (dx1c - dx0c) / totalSpan;
  if (!(decimalFraction >= 0.05 && decimalFraction <= 0.95)) {
    decimalFraction = rw / math.max(1.0, dw + rw);
  }
  final intBand = {
    'x': ix0c,
    'y': intY[0],
    'width': math.max(4.0, ix1c - ix0c),
    'height': math.max(4.0, intY[1] - intY[0]),
  };
  final decBand = {
    'x': dx0c,
    'y': decY[0],
    'width': math.max(4.0, dx1c - dx0c),
    'height': math.max(4.0, decY[1] - decY[0]),
  };
  final combined = {
    'x': combinedX0,
    'y': combinedY0,
    'width': math.max(4.0, combinedX1 - combinedX0),
    'height': math.max(4.0, combinedY1 - combinedY0),
  };
  return {
    'side': side,
    'intBand': intBand,
    'decBand': decBand,
    'combinedBand': combined,
    'decimalFraction': roundN(decimalFraction, 6),
    'verticalSource': verticalSource,
    'geometryOrigin': 'dark_red_bands',
  };
}

Map<String, dynamic> _cropXyxy(
    Map band, double padLeft, double padRight, double padY, List<int> imageSize) {
  final W = imageSize[0], H = imageSize[1];
  final x = dnum(band['x']), y = dnum(band['y']);
  final w = dnum(band['width']), h = dnum(band['height']);
  return _clampRect(x - padLeft * w, y - padY * h, x + w + padRight * w, y + h + padY * h, W, H);
}

Map<String, dynamic> _bandByRole(Map<String, dynamic> geometry, String role) {
  if (role == kBandCombinedNarrow || role == kBandCombinedWide) {
    return asDynMap(geometry['combinedBand']);
  }
  if (role == kBandInteger) return asDynMap(geometry['intBand']);
  return asDynMap(geometry['decBand']);
}

List<Map<String, dynamic>> buildCropPlan(
    Map<String, dynamic> geometry, Map<String, dynamic> cfg, List<int> imageSize,
    {String plan = 'full'}) {
  final recCfg = asDynMap(cfg['recovery']);
  final pad = asDynMap(recCfg['pad']);
  final heights = asDynMap(recCfg['ocrHeight']);
  final specs = <Map<String, dynamic>>[];
  if (plan == 'minimal') {
    final minimal = recCfg['minimalPlan'] as List;
    for (var idx = 0; idx < minimal.length; idx++) {
      final item = asDynMap(minimal[idx]);
      final role = sstr(item['band']);
      final band = _bandByRole(geometry, role);
      Map<String, dynamic> rect;
      if (role == kBandCombinedNarrow) {
        rect = _cropXyxy(band, 0.0, 0.0, dnum(pad['combinedYFactor']), imageSize);
      } else if (role == kBandCombinedWide) {
        rect = _cropXyxy(band, dnum(pad['combinedWideXFactor']), dnum(pad['combinedWideXFactor']),
            dnum(pad['combinedYFactor']), imageSize);
      } else if (role == kBandInteger) {
        rect = _cropXyxy(band, dnum(pad['intLeftFactor']), dnum(pad['intRightFactor']),
            dnum(pad['intYFactor']), imageSize);
      } else {
        rect = _cropXyxy(band, dnum(pad['decLeftFactor']), dnum(pad['decRightFactor']),
            dnum(pad['decYFactor']), imageSize);
      }
      specs.add({
        'specId': 'min${idx.toString().padLeft(2, '0')}-$role-${item['mode']}-h${inum(item['height'])}',
        'bandRole': role,
        'mode': item['mode'],
        'targetHeight': inum(item['height']),
        'cropBox': rect,
      });
    }
    return specs;
  }
  if (plan == 'full') {
    final extras = (recCfg['extraCropSpecs'] as List?) ?? const [];
    for (final ex in extras) {
      final extra = asDynMap(ex);
      final role = sstr(extra['band'], kBandCombinedNarrow);
      final band = _bandByRole(geometry, role);
      final extraPad = asDynMap(extra['pad']);
      final rect = _cropXyxy(band, dnum(extraPad['left']), dnum(extraPad['right']),
          dnum(extraPad['y']), imageSize);
      final spec = <String, dynamic>{
        'specId': sstr(
            extra['id'], 'extra-${extra['mode']}-h${inum(extra['height'], 96)}'),
        'bandRole': role,
        'mode': sstr(extra['mode'], 'raw'),
        'targetHeight': inum(extra['height'], 96),
        'cropBox': rect,
      };
      if (extra['weight'] != null) spec['weight'] = dnum(extra['weight']);
      specs.add(spec);
    }
  }
  final modes = stringList(asDynMap(recCfg['modes'])['full']);
  final bandSpecs = [
    (kBandInteger, dnum(pad['intLeftFactor']), dnum(pad['intRightFactor']), dnum(pad['intYFactor']),
        inum(heights['int'])),
    (kBandDecimal, dnum(pad['decLeftFactor']), dnum(pad['decRightFactor']), dnum(pad['decYFactor']),
        inum(heights['dec'])),
    (kBandCombinedNarrow, dnum(pad['combinedNarrowXFactor']), dnum(pad['combinedNarrowXFactor']),
        dnum(pad['combinedYFactor']), inum(heights['combinedNarrow'])),
    (kBandCombinedWide, dnum(pad['combinedWideXFactor']), dnum(pad['combinedWideXFactor']),
        dnum(pad['combinedYFactor']), inum(heights['combinedWide'])),
  ];
  for (final bs in bandSpecs) {
    final band = _bandByRole(geometry, bs.$1);
    for (final mode in modes.isEmpty ? ['raw', 'ac', 'clahe'] : modes) {
      specs.add({
        'specId': '${bs.$1}-$mode-h${bs.$5}',
        'bandRole': bs.$1,
        'mode': mode,
        'targetHeight': bs.$5,
        'cropBox': _cropXyxy(band, bs.$2, bs.$3, bs.$4, imageSize),
      });
    }
  }
  return specs;
}

BgrImage? preprocessCropForOcr(BgrImage crop, String mode, int targetHeight) {
  if (crop.height < 2 || crop.width < 2) return null;
  BgrImage base;
  if (mode == 'raw') {
    base = crop;
  } else {
    final gray = crop.toGray();
    final w = crop.width, h = crop.height;
    Uint8List outGray;
    if (mode == 'ac') {
      final p2 = u8Percentile(gray, 2);
      final p98 = u8Percentile(gray, 98);
      final denom = math.max(1.0, p98 - p2);
      outGray = Uint8List(gray.length);
      for (var i = 0; i < gray.length; i++) {
        outGray[i] = ((gray[i] - p2) * 255.0 / denom).round().clamp(0, 255);
      }
    } else if (mode == 'clahe') {
      outGray = claheGray(gray, w, h, clipLimit: 2.0, tiles: 4);
    } else if (mode == 'gamma20') {
      outGray = Uint8List(gray.length);
      for (var i = 0; i < gray.length; i++) {
        final t = gray[i] / 255.0;
        outGray[i] = (t * t * 255.0).round().clamp(0, 255);
      }
    } else if (mode == 'binary') {
      var bs = math.max(15, (h * 0.25).round());
      if (bs % 2 == 0) bs += 1;
      final limit = (math.min(h, w) ~/ 2) * 2 - 1;
      if (limit >= 3) bs = math.min(bs, limit);
      outGray = adaptiveThresholdGray(gray, w, h, bs, 2);
    } else {
      return null;
    }
    base = grayToBgr(outGray, w, h);
  }
  final newW = math.max(8, (base.width * targetHeight / base.height).round());
  if (base.height == targetHeight) return base.copy();
  return resizeBicubic(base, newW, targetHeight);
}

// ---------------------------------------------------------------------------
// Token normalization
// ---------------------------------------------------------------------------

bool _isSpaceRuneLocal(int r) =>
    r == 0x20 || (r >= 0x09 && r <= 0x0D) || r == 0xA0 || r == 0x3000 || r == 0x2000;

bool _isPunctuationRune(int r) {
  final ch = String.fromCharCode(r);
  if ('.,-_:;/\\[](){}"\''.contains(ch)) return true;
  // ASCII punctuation/symbols that Python's unicodedata.category(ch) starts with "P".
  if (r >= 0x21 && r <= 0x2F) return true; // ! " # $ % & ' ( ) * + , - . /
  if (r >= 0x3A && r <= 0x40) return true; // : ; < = > ? @
  if (r >= 0x5B && r <= 0x5E) return true; // [ \ ] ^
  if (r == 0x5F) return true; // _
  if (r == 0x60) return true; // `
  if (r >= 0x7B && r <= 0x7E) return r != 0x7C; // { } ~ (| maps to '1')
  if (r == 0x7C) return false;
  // Common Unicode punctuation/symbols matching Python unicodedata category P*.
  if (r == 0x00A1 || r == 0x00A7 || r == 0x00AB || r == 0x00B6 || r == 0x00B7 ||
      r == 0x00BB || r == 0x00BF || r == 0x0387 || r == 0x055A || r == 0x055B ||
      r == 0x055C || r == 0x055D || r == 0x055E || r == 0x055F || r == 0x0589 ||
      r == 0x058A || r == 0x05BE || r == 0x05C0 || r == 0x05C3 || r == 0x05C6 ||
      r == 0x05F3 || r == 0x05F4 || r == 0x060C || r == 0x061B || r == 0x061F ||
      r == 0x06D4 || r == 0x0700 || r == 0x0701 || r == 0x0702 || r == 0x0703 ||
      r == 0x0704 || r == 0x0705 || r == 0x0706 || r == 0x0707 || r == 0x0708 ||
      r == 0x0709 || r == 0x070A || r == 0x070B || r == 0x070C || r == 0x070D ||
      r == 0x0964 || r == 0x0965 || r == 0x0970) {
    return true;
  }
  if (r >= 0x066A && r <= 0x066D) return true;
  if (r >= 0x2000 && r <= 0x206F) return true; // general punctuation
  if (r >= 0x2E00 && r <= 0x2E7F) return true; // supplemental punctuation
  if (r >= 0x3001 && r <= 0x303F) return true; // CJK symbols/punctuation
  if (r >= 0xFE10 && r <= 0xFE19) return true;
  if (r >= 0xFE30 && r <= 0xFE6B) return true;
  if (r >= 0xFF01 && r <= 0xFF0F) return true;
  if (r >= 0xFF1A && r <= 0xFF20) return true;
  if (r >= 0xFF3B && r <= 0xFF40) return true;
  if (r >= 0xFF5B && r <= 0xFF65) return true;
  return false;
}

Map<String, dynamic> normalizeCropText(
    String rawText, String bandRole, Map<String, dynamic> cfg) {
  final recCfg = asDynMap(cfg['recovery']);
  final n = asDynMap(recCfg['normalization']);
  final scoring = asDynMap(recCfg['scoring']);
  final folded = foldUnicode(rawText);
  final punctuation = sstr(n['ignoredPunctuation']);
  final lookalike = asDynMap(n['lookalikeMap']);
  final cjk = asDynMap(n['cjkLookalikeMap']);
  final allowLookalikes = bval(n['allowLookalikes'], true);
  final chars = <String>[];
  final ignored = StringBuffer();
  final lookalikeApplied = <Map<String, dynamic>>[];
  final unknown = <Map<String, dynamic>>[];
  for (final r in folded.runes) {
    final ch = String.fromCharCode(r);
    if (_isSpaceRuneLocal(r)) {
      ignored.write(ch);
      continue;
    }
    if (punctuation.contains(ch) || _isPunctuationRune(r)) {
      ignored.write(ch);
      continue;
    }
    if (r >= 0x30 && r <= 0x39) {
      chars.add(ch);
      continue;
    }
    if (cjk.containsKey(ch) && allowLookalikes) {
      final mapped = sstr(cjk[ch]);
      chars.add(mapped);
      lookalikeApplied.add({'from': ch, 'to': mapped, 'kind': 'cjk'});
      continue;
    }
    if (lookalike.containsKey(ch) && allowLookalikes) {
      final mapped = sstr(lookalike[ch]);
      chars.add(mapped);
      lookalikeApplied.add({'from': ch, 'to': mapped, 'kind': 'latin'});
      continue;
    }
    unknown.add({'char': ch, 'index': chars.length});
  }
  final totalKnown = chars.length;
  final totalChars = totalKnown + unknown.length;
  final knownRatio = totalChars > 0 ? totalKnown / totalChars : 0.0;
  final digits = chars.join();
  final reasons = <String>[];
  var minDigits = 1;
  if (bandRole == kBandInteger) {
    minDigits = inum(scoring['minDigitsInteger'], 2);
  } else if (bandRole == kBandDecimal) {
    minDigits = inum(scoring['minDigitsDecimal'], 1);
  }
  if (digits.length < minDigits) reasons.add('too_few_digits');
  if (unknown.length > inum(n['maxUnknownChars'])) reasons.add('unknown_characters');
  if (knownRatio < dnum(n['minKnownRatio'], 0.85)) reasons.add('known_ratio_below_threshold');
  if (digits.isEmpty) reasons.add('no_digits');
  if (bandRole == kBandCombinedNarrow || bandRole == kBandCombinedWide) {
    if (digits.length < inum(scoring['minTotalDigitsCombined'], 2)) {
      reasons.add('too_few_combined_digits');
    }
  }
  final accepted = reasons.isEmpty;
  return {
    'rawText': rawText,
    'foldedText': folded,
    'digits': digits,
    'digitCount': digits.length,
    'knownRatio': roundN(knownRatio, 4),
    'unknownChars': unknown,
    'lookalikeApplied': lookalikeApplied,
    'ignoredCharacters': ignored.toString(),
    'accepted': accepted,
    'rejectReasons': reasons,
    'rationale': accepted
        ? 'numeric_band_token_with_explicit_lookalike_and_separator_policy'
        : 'rejected:${reasons.join(',')}',
  };
}

Map<String, dynamic> splitCombinedDigits(
    String digits, double decimalFraction, Map<String, dynamic> cfg) {
  final recCfg = asDynMap(cfg['recovery']);
  final sc = asDynMap(recCfg['scoring']);
  final splitCfg = asDynMap(recCfg['split']);
  final maxDec = inum(splitCfg['maxDecimalDigits'], 4);
  final policy = asDynMap(cfg['readingPolicyV3']);
  final expectedInt = inum(policy['expectedIntegerDigits']);
  final expectedDec = inum(policy['expectedFractionalDigits']);
  final n = digits.length;
  if (n < 2) return {'ok': false, 'reason': 'too_few_digits'};
  if (expectedInt >= 1 && expectedDec >= 1 && n == expectedInt + expectedDec) {
    return {
      'ok': true,
      'integerText': digits.substring(0, expectedInt),
      'fractionalText': digits.substring(expectedInt),
      'method': 'standard_layout_split',
      'decimalFraction': roundN(decimalFraction, 6),
      'fractionalDigitCount': expectedDec,
      'uncertain': false,
    };
  }
  var decCount = (n * decimalFraction).round();
  decCount = math.max(1, math.min(maxDec, decCount));
  var intCount = n - decCount;
  final intMin = inum(sc['minDigitsInteger'], 2);
  if (intCount < math.max(1, intMin)) {
    intCount = math.max(1, intMin);
    decCount = n - intCount;
    if (decCount < 1) return {'ok': false, 'reason': 'split_leaves_empty_decimal'};
  }
  return {
    'ok': true,
    'integerText': digits.substring(0, intCount),
    'fractionalText': digits.substring(intCount),
    'method': 'band_width_ratio_split',
    'decimalFraction': roundN(decimalFraction, 6),
    'fractionalDigitCount': decCount,
    'uncertain': true,
  };
}

Map<String, dynamic>? recoverBoundaryMergedSplit(
    String digits, Set<String> perbandIntTexts, double decimalFraction, Map<String, dynamic> cfg) {
  final policy = asDynMap(cfg['readingPolicyV3']);
  final expectedInt = inum(policy['expectedIntegerDigits']);
  final expectedDec = inum(policy['expectedFractionalDigits']);
  if (expectedInt < 1 || expectedDec < 1) return null;
  if (digits.length != expectedInt + expectedDec - 1) return null;
  final intText = digits.substring(0, expectedInt);
  if (!perbandIntTexts.contains(intText)) return null;
  final suffix = digits.substring(expectedInt);
  if (suffix.length != expectedDec - 1) return null;
  final fracText = intText[intText.length - 1] + suffix;
  return {
    'ok': true,
    'integerText': intText,
    'fractionalText': fracText,
    'method': 'boundary_duplicate_digit_recovery',
    'decimalFraction': roundN(decimalFraction, 6),
    'fractionalDigitCount': expectedDec,
    'uncertain': true,
  };
}

// ---------------------------------------------------------------------------
// Recovery execution and aggregation
// ---------------------------------------------------------------------------

double _modeWeight(Map<String, dynamic> cfg, String mode) {
  final weights = asDynMap(asDynMap(cfg['recovery'])['preprocessingWeights']);
  return dnum(weights[mode], 1.0);
}

double _recordWeight(Map<String, dynamic> cfg, Map<String, dynamic> record) {
  if (record['specWeight'] != null) return dnum(record['specWeight']);
  return _modeWeight(cfg, sstr(record['mode'], 'raw'));
}

Map<String, double>? _roleBandBox(Map<String, dynamic> geometry, String bandRole) {
  if (bandRole == kBandInteger) return asDynMap(geometry['intBand']).map((k, v) => MapEntry(k, dnum(v)));
  if (bandRole == kBandDecimal) return asDynMap(geometry['decBand']).map((k, v) => MapEntry(k, dnum(v)));
  return asDynMap(geometry['combinedBand']).map((k, v) => MapEntry(k, dnum(v)));
}

List<Map<String, dynamic>> _summarizeObservations(
    Map<String, List<Map<String, dynamic>>> obsByText, Map<String, dynamic> cfg, String role,
    Map<String, dynamic>? geometryOriginal) {
  final sc = asDynMap(asDynMap(cfg['recovery'])['scoring']);
  final sat = math.max(0.5, dnum(sc['supportSaturation'], 3.0));
  final floor = dnum(sc['supportFloor'], 0.70);
  final span = dnum(sc['supportSpan'], 0.30);
  final extraBonus = dnum(sc['variantBonusPerExtra'], 0.03);
  final maxVariantBonus = dnum(sc['maxVariantBonus'], 0.12);
  final peakW = dnum(sc['peakConfidenceWeight'], 0.0);
  final groups = <Map<String, dynamic>>[];
  for (final entry in obsByText.entries) {
    final text = entry.key;
    final observations = entry.value;
    var weightSum = 0.0;
    for (final o in observations) {
      weightSum += dnum(o['weight']);
    }
    if (weightSum <= 0) continue;
    var confMean = 0.0, maxConf = 0.0, penalty = 0.0;
    final distinct = <String>{};
    final sourceKinds = <String>{};
    for (final o in observations) {
      final w = dnum(o['weight']);
      final conf = dnum(o['confidence']);
      confMean += conf * w;
      if (conf > maxConf) maxConf = conf;
      penalty += dnum(o['scorePenalty']) * w;
      distinct.add(sstr(o['variantId']));
      sourceKinds.add(sstr(o['source']));
    }
    confMean /= weightSum;
    penalty /= weightSum;
    final supportFactor = floor + span * math.min(1.0, weightSum / sat);
    final variantBonus = math.min(maxVariantBonus, extraBonus * math.max(0, distinct.length - 1));
    final effConf = (1.0 - peakW) * confMean + peakW * maxConf;
    final score = clip01(effConf * supportFactor + variantBonus - penalty);
    Map<String, dynamic>? box;
    if (geometryOriginal != null) {
      final b = geometryOriginal[role == kBandInteger ? 'intBand' : 'decBand'];
      if (b is Map) box = asDynMap(b).map((k, v) => MapEntry(k, dnum(v)));
    }
    if (box == null) {
      final boxed = observations.where((o) => o['box'] is Map).toList();
      if (boxed.isNotEmpty) {
        boxed.sort((a, b) {
          final c = dnum(a['weight']).compareTo(dnum(b['weight']));
          if (c != 0) return c;
          return dnum(a['confidence']).compareTo(dnum(b['confidence']));
        });
        box = asDynMap(boxed.last['box']).map((k, v) => MapEntry(k, dnum(v)));
      }
    }
    final distinctSorted = distinct.toList()..sort();
    final sourcesSorted = sourceKinds.toList()..sort();
    groups.add({
      'text': text,
      'role': role,
      'score': roundN(score, 4),
      'scorePenalty': roundN(penalty, 4),
      'confidenceWeightedMean': roundN(confMean, 4),
      'effectiveConfidence': roundN(effConf, 4),
      'maxConfidence': roundN(maxConf, 4),
      'maxObservationConfidence': roundN(maxConf, 4),
      'supportWeight': roundN(weightSum, 4),
      'observationCount': observations.length,
      'distinctVariantCount': distinct.length,
      'supportingVariants': distinctSorted,
      'sourceKinds': sourcesSorted,
      'onStrip': true,
      'box': box,
      'observations': observations,
    });
  }
  groups.sort((a, b) {
    final c = dnum(b['score']).compareTo(dnum(a['score']));
    if (c != 0) return c;
    final w = dnum(b['supportWeight']).compareTo(dnum(a['supportWeight']));
    if (w != 0) return w;
    return sstr(a['text']).compareTo(sstr(b['text']));
  });
  return groups;
}

List<Map<String, dynamic>> _summarizePairs(
    Map<String, List<Map<String, dynamic>>> pairObs, Map<String, dynamic> cfg,
    Map<String, dynamic>? geometryOriginal) {
  final sc = asDynMap(asDynMap(cfg['recovery'])['scoring']);
  final sat = math.max(0.5, dnum(sc['supportSaturation'], 3.0));
  final floor = dnum(sc['supportFloor'], 0.70);
  final span = dnum(sc['supportSpan'], 0.30);
  final extraBonus = dnum(sc['variantBonusPerExtra'], 0.03);
  final maxVariantBonus = dnum(sc['maxVariantBonus'], 0.12);
  final peakW = dnum(sc['peakConfidenceWeight'], 0.0);
  Map<String, dynamic>? intBox;
  Map<String, dynamic>? decBox;
  if (geometryOriginal != null) {
    if (geometryOriginal['intBand'] is Map) {
      intBox = asDynMap(geometryOriginal['intBand']).map((k, v) => MapEntry(k, dnum(v)));
    }
    if (geometryOriginal['decBand'] is Map) {
      decBox = asDynMap(geometryOriginal['decBand']).map((k, v) => MapEntry(k, dnum(v)));
    }
  }
  final geomBox = intBox != null && decBox != null
      ? unionBox(intBox, decBox)
      : (intBox ?? decBox);
  final pairs = <Map<String, dynamic>>[];
  for (final entry in pairObs.entries) {
    final keys = decodePair(entry.key);
    final intText = keys.$1, decText = keys.$2;
    final observations = entry.value;
    var weightSum = 0.0;
    for (final o in observations) {
      weightSum += dnum(o['weight']);
    }
    if (weightSum <= 0) continue;
    var confMean = 0.0, maxConf = 0.0, penalty = 0.0;
    final distinct = <String>{};
    final trims = <int>{};
    for (final o in observations) {
      final w = dnum(o['weight']);
      final conf = dnum(o['confidence']);
      confMean += conf * w;
      if (conf > maxConf) maxConf = conf;
      penalty += dnum(o['scorePenalty']) * w;
      distinct.add(sstr(o['variantId']));
      trims.add(inum(o['trimmedLeading']));
    }
    confMean /= weightSum;
    penalty /= weightSum;
    final supportFactor = floor + span * math.min(1.0, weightSum / sat);
    final variantBonus = math.min(maxVariantBonus, extraBonus * math.max(0, distinct.length - 1));
    final effConf = (1.0 - peakW) * confMean + peakW * maxConf;
    final score = clip01(effConf * supportFactor + variantBonus - penalty);
    var box = geomBox;
    if (box == null) {
      final boxed = observations.where((o) => o['box'] is Map).toList();
      if (boxed.isNotEmpty) {
        boxed.sort((a, b) {
          final c = dnum(a['weight']).compareTo(dnum(b['weight']));
          if (c != 0) return c;
          return dnum(a['confidence']).compareTo(dnum(b['confidence']));
        });
        box = asDynMap(boxed.last['box']).map((k, v) => MapEntry(k, dnum(v)));
      }
    }
    final distinctSorted = distinct.toList()..sort();
    final trimsSorted = trims.toList()..sort();
    pairs.add({
      'integerText': intText,
      'fractionalText': decText,
      'score': roundN(score, 4),
      'scorePenalty': roundN(penalty, 4),
      'confidenceWeightedMean': roundN(confMean, 4),
      'effectiveConfidence': roundN(effConf, 4),
      'maxConfidence': roundN(maxConf, 4),
      'supportWeight': roundN(weightSum, 4),
      'observationCount': observations.length,
      'distinctVariantCount': distinct.length,
      'supportingVariants': distinctSorted,
      'trimmedLeadingCounts': trimsSorted,
      'onStrip': true,
      'box': box,
      'observations': observations,
    });
  }
  pairs.sort((a, b) {
    final c = dnum(b['score']).compareTo(dnum(a['score']));
    if (c != 0) return c;
    final w = dnum(b['supportWeight']).compareTo(dnum(a['supportWeight']));
    if (w != 0) return w;
    final i = sstr(a['integerText']).compareTo(sstr(b['integerText']));
    if (i != 0) return i;
    return sstr(a['fractionalText']).compareTo(sstr(b['fractionalText']));
  });
  return pairs;
}

List<Map<String, dynamic>> _reconcileDuplicateRecords(List<Map<String, dynamic>> records) {
  final duplicates = <Map<String, dynamic>>[];
  final seen = <Map<String, dynamic>>[];
  final accepted = records.where((r) => r['accepted'] == true).toList();
  final indexed = [for (var i = 0; i < accepted.length; i++) (i, accepted[i])];
  indexed.sort((a, b) {
    final c = dnum(b.$2['confidence']).compareTo(dnum(a.$2['confidence']));
    return c != 0 ? c : a.$1.compareTo(b.$1);
  });
  for (final e in indexed) {
    final record = e.$2;
    final digits = sstr(asDynMap(record['normalized'])['digits']);
    Map<String, dynamic>? duplicateOf;
    for (final kept in seen) {
      if (kept['bandRole'] == record['bandRole'] &&
          sstr(asDynMap(kept['normalized'])['digits']) == digits) {
        duplicateOf = kept;
        break;
      }
    }
    if (duplicateOf == null) {
      seen.add(record);
    } else {
      final entry = {
        'keptRecordId': duplicateOf['recordId'],
        'duplicateRecordId': record['recordId'],
        'bandRole': record['bandRole'],
        'digits': digits,
        'rawText': record['rawText'],
        'confidence': record['confidence'],
        'reason': 'same_band_role_and_normalized_digits',
      };
      duplicates.add(entry);
      final list = (duplicateOf['duplicates'] as List?) ?? <Map<String, dynamic>>[];
      list.add(entry);
      duplicateOf['duplicates'] = list;
    }
  }
  return duplicates;
}

Map<String, dynamic> _emptyRecovery(String plan) => {
      'status': 'NOT_LOCALIZED',
      'plan': plan,
      'records': <Map<String, dynamic>>[],
      'integerGroups': <Map<String, dynamic>>[],
      'decimalGroups': <Map<String, dynamic>>[],
      'combinedPairs': <Map<String, dynamic>>[],
      'duplicates': <Map<String, dynamic>>[],
      'rejectedRecordCount': 0,
      'acceptedRecordCount': 0,
      'geometry': null,
      'summary': {
        'acceptedRecordCount': 0,
        'totalRecordCount': 0,
        'validRecordRatio': 0.0,
        'meanTokenConfidence': 0.0,
        'bestIntegerScore': 0.0,
        'bestDecimalScore': 0.0,
        'bestPairScore': 0.0,
      },
      'timingsMs': {'crop_ocr_ms': 0.0, 'records': 0, 'total_ms': 0.0},
      'groundTruthUsed': false,
    };

Map<String, dynamic> _recordBase(Map<String, dynamic> record, int index, double weight,
    {String source = 'perBand', int trimmedLeading = 0}) {
  return {
    'source': source,
    'variantId': record['variantId'],
    'mode': record['mode'],
    'targetHeight': record['targetHeight'],
    'confidence': record['confidence'],
    'weight': weight,
    'rawText': record['rawText'],
    'confidenceObserved': record['confidence'],
    'trimmedLeading': trimmedLeading,
    'box': record['bandBoxOriginal'],
  };
}

Future<Map<String, dynamic>> runRecovery(
    BgrImage hypothesisBgr,
    Map<String, dynamic>? localization,
    int rotation,
    List<int> originalSize,
    CropRecognizer? recognizeCrop,
    Map<String, dynamic> cfg,
    {String plan = 'full'}) async {
  final W = hypothesisBgr.width, H = hypothesisBgr.height;
  final selected = localization != null && localization['selected'] is Map
      ? asDynMap(localization['selected'])
      : null;
  final geometry = selected != null ? bandGeometry(selected, [W, H]) : null;
  if (geometry == null) return _emptyRecovery(plan);
  final geometryOriginal = <String, dynamic>{
    'intBand': mapXywhToOriginal(asDynMap(geometry['intBand']), rotation, originalSize[0], originalSize[1]),
    'decBand': mapXywhToOriginal(asDynMap(geometry['decBand']), rotation, originalSize[0], originalSize[1]),
    'combinedBand':
        mapXywhToOriginal(asDynMap(geometry['combinedBand']), rotation, originalSize[0], originalSize[1]),
    'side': geometry['side'],
    'decimalFraction': geometry['decimalFraction'],
    'verticalSource': geometry['verticalSource'],
    'geometryOrigin': geometry['geometryOrigin'],
    'hypothesisFrameBands': {
      'intBand': geometry['intBand'],
      'decBand': geometry['decBand'],
      'combinedBand': geometry['combinedBand'],
    },
  };
  final specs = buildCropPlan(geometry, cfg, [W, H], plan: plan);
  final records = <Map<String, dynamic>>[];
  var cropMs = 0.0;
  if (recognizeCrop != null) {
    for (final spec in specs) {
      final rect = asDynMap(spec['cropBox']);
      final rw = inum(rect['width']), rh = inum(rect['height']);
      if (rw < 2 || rh < 2) continue;
      final rx = inum(rect['x']), ry = inum(rect['y']);
      final crop = hypothesisBgr.crop(rx, ry, rw, rh);
      final prepared = preprocessCropForOcr(crop, sstr(spec['mode']), inum(spec['targetHeight']));
      if (prepared == null) continue;
      final sw = Stopwatch()..start();
      final recognized = await recognizeCrop(prepared);
      cropMs += sw.elapsedMicroseconds / 1000.0;
      final rawText = recognized.text;
      final confidence = recognized.confidence.isFinite ? recognized.confidence : 0.0;
      final role = sstr(spec['bandRole']);
      final norm = normalizeCropText(rawText, role, cfg);
      final band = _roleBandBox(geometry, role);
      records.add({
        'recordId': '${spec['specId']}-r${records.length.toString().padLeft(2, '0')}',
        'variantId': spec['specId'],
        'bandRole': role,
        'mode': spec['mode'],
        'targetHeight': inum(spec['targetHeight']),
        'cropBoxHypothesis': Map<String, dynamic>.from(rect),
        'cropBoxOriginal':
            mapXywhToOriginal(rect, rotation, originalSize[0], originalSize[1]),
        'bandBoxHypothesis': {
          for (final k in ['x', 'y', 'width', 'height']) k: roundN(dnum(band?[k]), 2)
        },
        'bandBoxOriginal':
            mapXywhToOriginal(band!, rotation, originalSize[0], originalSize[1]),
        'rawText': rawText,
        'confidence': roundN(confidence.clamp(0.0, 1.0), 4),
        'normalized': norm,
        'accepted': norm['accepted'] == true,
        'duplicates': <Map<String, dynamic>>[],
        'specWeight': spec['weight'],
      });
    }
  }
  final intObs = <String, List<Map<String, dynamic>>>{};
  final decObs = <String, List<Map<String, dynamic>>>{};
  final pairObs = <String, List<Map<String, dynamic>>>{};
  final recCfg = asDynMap(cfg['recovery']);
  final sc = asDynMap(recCfg['scoring']);
  final splitCfg = asDynMap(recCfg['split']);
  final maxTrim = inum(splitCfg['maxTrimmedArtifactChars'], 2);
  final trimFactor = dnum(sc['trimWeightFactor'], 0.85);
  final combinedPartWeight = dnum(sc['combinedPartWeight'], 0.95);
  // Pass 1: per-band observations.
  for (final record in records) {
    if (record['accepted'] != true) continue;
    final role = sstr(record['bandRole']);
    if (role != kBandInteger && role != kBandDecimal) continue;
    final baseWeight = _recordWeight(cfg, record);
    final digits = sstr(asDynMap(record['normalized'])['digits']);
    final conf = dnum(record['confidence']);
    final obs = {
      'source': 'perBand',
      'variantId': record['variantId'],
      'mode': record['mode'],
      'targetHeight': record['targetHeight'],
      'confidence': conf,
      'weight': baseWeight,
      'rawText': record['rawText'],
      'confidenceObserved': conf,
      'box': record['bandBoxOriginal'],
      'trimmedLeading': 0,
    };
    (role == kBandInteger ? intObs : decObs).putIfAbsent(digits, () => []).add(obs);
  }
  final perbandIntTexts = intObs.keys.toSet();
  final perbandDecTexts = decObs.keys.toSet();
  int? perbandIntLen;
  int? perbandDecMinLen;
  if (intObs.isNotEmpty && decObs.isNotEmpty) {
    String topInt = '';
    var bestWeight = -1.0;
    var bestLen = -1;
    for (final entry in intObs.entries) {
      var w = 0.0;
      for (final o in entry.value) {
        w += dnum(o['weight']);
      }
      if (w > bestWeight || (w == bestWeight && entry.key.length > bestLen)) {
        bestWeight = w;
        bestLen = entry.key.length;
        topInt = entry.key;
      }
    }
    perbandIntLen = topInt.length;
    perbandDecMinLen = decObs.keys.map((k) => k.length).reduce(math.min);
  }
  // Pass 2: combined tokens.
  for (final record in records) {
    if (record['accepted'] != true) continue;
    final role = sstr(record['bandRole']);
    if (role != kBandCombinedNarrow && role != kBandCombinedWide) continue;
    final baseWeight = _recordWeight(cfg, record);
    final digits = sstr(asDynMap(record['normalized'])['digits']);
    final maxInt = inum(sc['maxIntegerDigits'], 8);
    final policy = asDynMap(cfg['readingPolicyV3']);
    final expectedInt = inum(policy['expectedIntegerDigits']);
    final expectedDec = inum(policy['expectedFractionalDigits']);
    final standardTotal = expectedInt + expectedDec;
    final standardPerbandInts = {
      for (final t in perbandIntTexts)
        if (expectedInt >= 1 && t.length == expectedInt) t
    };
    if (standardTotal >= 2 &&
        digits.length < standardTotal &&
        standardPerbandInts.isNotEmpty &&
        perbandDecTexts.isEmpty) {
      final merged = recoverBoundaryMergedSplit(
          digits, standardPerbandInts, dnum(geometry['decimalFraction']), cfg);
      if (merged == null) {
        record['splitSkipped'] = 'combined_token_shorter_than_standard_layout';
        continue;
      }
      final intText = sstr(merged['integerText']), decText = sstr(merged['fractionalText']);
      final partWeight = combinedPartWeight * baseWeight * trimFactor;
      final partObs = _recordBase(record, 0, partWeight, source: 'combinedSplit');
      partObs['splitMethod'] = merged['method'];
      partObs['split'] = merged;
      intObs.putIfAbsent(intText, () => []).add(Map<String, dynamic>.from(partObs));
      decObs.putIfAbsent(decText, () => []).add(Map<String, dynamic>.from(partObs));
      final po = Map<String, dynamic>.from(partObs)..remove('split');
      pairObs.putIfAbsent(encodePair(intText, decText), () => []).add(po);
      continue;
    }
    if (perbandIntLen != null && perbandDecMinLen != null) {
      final expectedLen = perbandIntLen + perbandDecMinLen;
      if (digits.length < expectedLen) {
        record['splitSkipped'] = 'combined_token_shorter_than_per_band_evidence';
        continue;
      }
    }
    for (var trim = 0; trim <= maxTrim; trim++) {
      if (trim >= digits.length) break;
      final trimmed = digits.substring(trim);
      if (trimmed.length < 2) break;
      if (trim > 0 && (digits.length - trim) > maxInt + inum(splitCfg['maxDecimalDigits'], 4)) {
        continue;
      }
      if (trim > 0 && perbandIntTexts.isEmpty) continue;
      final split = splitCombinedDigits(trimmed, dnum(geometry['decimalFraction']), cfg);
      if (split['ok'] != true) continue;
      final intText = sstr(split['integerText']), decText = sstr(split['fractionalText']);
      if (intText.length < inum(sc['minDigitsInteger'], 2) || intText.length > maxInt) continue;
      if (perbandIntLen != null &&
          perbandDecMinLen != null &&
          digits.length == perbandIntLen + perbandDecMinLen &&
          intText.length != perbandIntLen) {
        continue;
      }
      if (decText.length < inum(sc['minDigitsDecimal'], 1) ||
          decText.length > inum(splitCfg['maxDecimalDigits'], 4)) {
        continue;
      }
      if (trim > 0 && !perbandIntTexts.contains(intText)) continue;
      final trimW = trim > 0 ? math.pow(trimFactor, trim).toDouble() : 1.0;
      final partWeight = combinedPartWeight * baseWeight * trimW;
      final partObs = _recordBase(record, 0, partWeight, source: 'combinedSplit', trimmedLeading: trim);
      partObs['splitMethod'] = split['method'];
      partObs['split'] = split;
      intObs.putIfAbsent(intText, () => []).add(Map<String, dynamic>.from(partObs));
      decObs.putIfAbsent(decText, () => []).add(Map<String, dynamic>.from(partObs));
      final po = Map<String, dynamic>.from(partObs)..remove('split');
      pairObs.putIfAbsent(encodePair(intText, decText), () => []).add(po);
    }
  }
  final intGroups =
      _summarizeObservations(intObs, cfg, kBandInteger, geometryOriginal);
  final decGroups =
      _summarizeObservations(decObs, cfg, kBandDecimal, geometryOriginal);
  final pairs = _summarizePairs(pairObs, cfg, geometryOriginal);
  final acceptedRecords = records.where((r) => r['accepted'] == true).toList();
  final accepted = acceptedRecords.length;
  double meanTokConf = 0.0;
  if (acceptedRecords.isNotEmpty) {
    var num = 0.0, den = 0;
    for (final r in acceptedRecords) {
      final dcount = math.max(1, inum(asDynMap(r['normalized'])['digitCount']));
      num += dnum(r['confidence']) * dcount;
      den += dcount;
    }
    meanTokConf = num / math.max(1, den);
  }
  final duplicates = _reconcileDuplicateRecords(records);
  final sum = <String, dynamic>{
    'acceptedRecordCount': accepted,
    'totalRecordCount': records.length,
    'validRecordRatio': roundN(accepted / math.max(1, records.length), 4),
    'meanTokenConfidence': roundN(meanTokConf, 4),
    'bestIntegerScore':
        intGroups.isEmpty ? 0.0 : intGroups.map((g) => dnum(g['score'])).reduce(math.max),
    'bestDecimalScore':
        decGroups.isEmpty ? 0.0 : decGroups.map((g) => dnum(g['score'])).reduce(math.max),
    'bestPairScore': pairs.isEmpty ? 0.0 : pairs.map((p) => dnum(p['score'])).reduce(math.max),
  };
  return {
    'status': accepted > 0 ? 'OK' : 'NO_VALID_TOKENS',
    'plan': plan,
    'records': records,
    'integerGroups': intGroups,
    'decimalGroups': decGroups,
    'combinedPairs': pairs,
    'duplicates': duplicates,
    'rejectedRecordCount': records.length - accepted,
    'acceptedRecordCount': accepted,
    'geometry': geometryOriginal,
    'summary': sum,
    'timingsMs': {'crop_ocr_ms': roundN(cropMs, 2), 'records': records.length},
    'groundTruthUsed': false,
  };
}

// ---------------------------------------------------------------------------
// Reading resolution v3
// ---------------------------------------------------------------------------

double boxOverlapFraction(Map box, Map region) {
  final bw = dnum(box['width']), bh = dnum(box['height']);
  final rw = dnum(region['width']), rh = dnum(region['height']);
  if (bw <= 0 || bh <= 0 || rw <= 0 || rh <= 0) return 0.0;
  final ix0 = math.max(dnum(box['x']), dnum(region['x']));
  final iy0 = math.max(dnum(box['y']), dnum(region['y']));
  final ix1 = math.min(dnum(box['x']) + bw, dnum(region['x']) + rw);
  final iy1 = math.min(dnum(box['y']) + bh, dnum(region['y']) + rh);
  final inter = math.max(0.0, ix1 - ix0) * math.max(0.0, iy1 - iy0);
  return math.min(1.0, inter / (bw * bh));
}

Map<String, dynamic> _extractFullImageObservations(
    List<Map<String, dynamic>> classifiedFull,
    Map<String, dynamic>? recovery,
    Map<String, dynamic>? localization,
    Map<String, dynamic> cfg) {
  final recCfg = asDynMap(cfg['recovery']);
  final sc = asDynMap(recCfg['scoring']);
  final stripCfg = asDynMap(cfg['stripContext']);
  final geometry = recovery != null && recovery['geometry'] is Map
      ? asDynMap(recovery['geometry'])
      : null;
  final localizationConf = dnum(localization?['confidence']);
  final localizationStatus = sstr(localization?['status'], 'NOT_FOUND');
  final localized = geometry != null;
  var reliable = localized && localizationConf >= dnum(stripCfg['minLocalizationConfidence'], 0.35);
  final minOverlap = dnum(stripCfg['minOverlap'], 0.20);
  final intObs = <String, List<Map<String, dynamic>>>{};
  final decObs = <String, List<Map<String, dynamic>>>{};
  final pairObs = <String, List<Map<String, dynamic>>>{};
  final suppressed = <Map<String, dynamic>>[];
  final reconciled = <Map<String, dynamic>>[];
  final proposals = <Map<String, dynamic>>[];
  final fullWeight = dnum(sc['fullImageWeight'], 0.50);
  final onStripFactor = 1.0 + dnum(stripCfg['onStripReadingBonus'], 0.10);
  final uncertainPenalty = dnum(stripCfg['offStripPenaltyWhenLocalizationUncertain'], 0.12);
  final offStripPenalty = dnum(stripCfg['offStripReadingPenalty'], 0.35);
  final combine = bval(stripCfg['suppressOffStripReading'], true);
  if (!localized) reliable = false;
  final policy = asDynMap(cfg['readingPolicyV3']);
  final expectedInt = inum(policy['expectedIntegerDigits'], 5);
  final expectedDec = inum(policy['expectedFractionalDigits'], 3);
  final standardTotal = expectedInt + expectedDec;
  int? perbandIntLen;
  int? perbandDecMinLen;
  final pbInt = <Map<String, dynamic>>[
    for (final g in ((recovery?['integerGroups'] as List?) ?? const []))
      if ((asDynMap(g)['sourceKinds'] as List? ?? const []).contains('perBand')) asDynMap(g)
  ];
  final pbDec = <Map<String, dynamic>>[
    for (final g in ((recovery?['decimalGroups'] as List?) ?? const []))
      if ((asDynMap(g)['sourceKinds'] as List? ?? const []).contains('perBand')) asDynMap(g)
  ];
  if (pbInt.isNotEmpty && pbDec.isNotEmpty) {
    final candIntLen = sstr(pbInt.first['text']).length;
    final candDecLen = pbDec.map((g) => sstr(g['text']).length).reduce(math.min);
    if (candIntLen + candDecLen == standardTotal) {
      perbandIntLen = candIntLen;
      perbandDecMinLen = candDecLen;
    }
  }
  for (final cand in classifiedFull) {
    final readingCls = asDynMap(asDynMap(cand['classification'])['meterReading']);
    if (cand['numericLike'] != true) continue;
    if ((readingCls['rejectedRules'] as List? ?? const [])
        .contains('contains_ascii_letters_likely_label')) {
      continue;
    }
    final digits = sstr(cand['digits']);
    if (digits.isEmpty) continue;
    final box = asDynMap(cand['boundingBox']).map((k, v) => MapEntry(k, dnum(v)));
    final subtype = sstr(readingCls['subtype'], 'unknown_band');
    var onStrip = false;
    var overlap = 0.0;
    var bandRole = (subtype == 'integer' || subtype == 'unknown_band')
        ? 'integer'
        : (subtype == 'fractional' ? 'decimal' : 'combined');
    if (geometry != null) {
      final combinedBand = asDynMap(geometry['combinedBand']);
      overlap = boxOverlapFraction(box, combinedBand);
      onStrip = overlap >= minOverlap;
      final ovInt = boxOverlapFraction(box, asDynMap(geometry['intBand']));
      final ovDec = boxOverlapFraction(box, asDynMap(geometry['decBand']));
      if (onStrip) {
        if (ovInt >= 0.15 && ovDec >= 0.15) {
          bandRole = 'combined';
        } else if (ovDec > ovInt) {
          bandRole = 'decimal';
        } else {
          bandRole = 'integer';
        }
      }
      if (onStrip &&
          bandRole == 'integer' &&
          digits.length == standardTotal &&
          digits.length > expectedInt) {
        bandRole = 'combined';
      }
    }
    var scorePenalty = 0.0;
    var weight = fullWeight;
    if (localized && !onStrip) {
      if (reliable && combine) {
        suppressed.add({
          'candidateId': cand['id'],
          'text': digits,
          'rawText': cand['rawText'],
          'boundingBox': box,
          'overlapWithStrip': roundN(overlap, 4),
          'reason': 'off_strip_full_image_reading_candidate_suppressed',
          'localizationConfidence': roundN(localizationConf, 4),
        });
        continue;
      }
      final penalty = !reliable ? uncertainPenalty : offStripPenalty;
      scorePenalty = penalty;
      weight = fullWeight * math.max(0.1, 1.0 - penalty);
      bandRole = bandRole == 'combined' ? 'integer' : bandRole;
    } else if (localized && onStrip) {
      weight = fullWeight * onStripFactor;
    }
    final confidence = dnum(cand['confidence']);
    final baseObs = <String, dynamic>{
      'source': 'fullImage',
      'variantId': 'fullImage-${cand['id']}',
      'mode': 'fullImage',
      'targetHeight': 0,
      'confidence': confidence,
      'weight': weight,
      'rawText': cand['rawText'],
      'confidenceObserved': confidence,
      'scorePenalty': scorePenalty,
      'onStrip': onStrip,
      'candidateId': cand['id'],
      'box': box,
      'trimmedLeading': 0,
    };
    proposals.add({
      'candidateId': cand['id'],
      'digits': digits,
      'role': bandRole,
      'onStrip': onStrip,
      'overlapWithStrip': roundN(overlap, 4),
      'confidence': confidence,
      'classifiedScore': readingCls['score'],
      'suppressed': false,
      'scorePenalty': scorePenalty,
    });
    if (bandRole == 'integer' || bandRole == 'decimal') {
      final obs = Map<String, dynamic>.from(baseObs);
      (bandRole == 'integer' ? intObs : decObs).putIfAbsent(digits, () => []).add(obs);
      final groups = bandRole == 'integer'
          ? ((recovery?['integerGroups'] as List?) ?? const [])
          : ((recovery?['decimalGroups'] as List?) ?? const []);
      final matching = [
        for (final g in groups)
          if (sstr(asDynMap(g)['text']) == digits) asDynMap(g)
      ];
      if (matching.isNotEmpty) {
        reconciled.add({
          'type': 'full_image_agrees_with_crop_recovery',
          'bandRole': bandRole,
          'text': digits,
          'fullImageCandidateId': cand['id'],
          'recoveryGroupText': matching.first['text'],
          'onStrip': onStrip,
        });
      }
      continue;
    }
    if (geometry == null) continue;
    final decimalFraction = dnum(geometry['decimalFraction'], 0.35);
    final maxTrim = inum(asDynMap(recCfg['split'])['maxTrimmedArtifactChars'], 2);
    final trimFactor = dnum(sc['trimWeightFactor'], 0.85);
    final combinedPartWeight = dnum(sc['combinedPartWeight'], 0.95);
    final perbandIntTexts = <String>{
      for (final g in ((recovery?['integerGroups'] as List?) ?? const []))
        if ((asDynMap(g)['sourceKinds'] as List? ?? const []).contains('perBand'))
          sstr(asDynMap(g)['text'])
    };
    final hasPerbandDecimal = ((recovery?['decimalGroups'] as List?) ?? const []).any(
        (g) => (asDynMap(g)['sourceKinds'] as List? ?? const []).contains('perBand'));
    final standardPerbandInts = {
      for (final t in perbandIntTexts)
        if (expectedInt >= 1 && t.length == expectedInt) t
    };
    for (var trim = 0; trim <= maxTrim; trim++) {
      if (trim >= digits.length) break;
      final trimmed = digits.substring(trim);
      if (trimmed.length < 2) break;
      if (trim > 0 && perbandIntTexts.isEmpty) continue;
      Map<String, dynamic>? merged;
      if (standardTotal >= 2 &&
          trimmed.length < standardTotal &&
          standardPerbandInts.isNotEmpty &&
          !hasPerbandDecimal) {
        merged =
            recoverBoundaryMergedSplit(trimmed, standardPerbandInts, decimalFraction, cfg);
        if (merged == null) continue;
      }
      Map<String, dynamic> split;
      if (merged != null) {
        split = merged;
      } else {
        if (perbandIntLen != null && perbandDecMinLen != null) {
          final expectedLen = perbandIntLen + perbandDecMinLen;
          if (trimmed.length < expectedLen) continue;
        }
        split = splitCombinedDigits(trimmed, decimalFraction, cfg);
        if (split['ok'] != true) continue;
      }
      final intText = sstr(split['integerText']), decText = sstr(split['fractionalText']);
      if (trim > 0 && !perbandIntTexts.contains(intText)) continue;
      if (perbandIntLen != null &&
          perbandDecMinLen != null &&
          trimmed.length == perbandIntLen + perbandDecMinLen &&
          intText.length != perbandIntLen) {
        continue;
      }
      var trimW = trim > 0 ? math.pow(trimFactor, trim).toDouble() : 1.0;
      if (split['method'] == 'boundary_duplicate_digit_recovery') {
        trimW *= trimFactor;
      }
      final partWeight = weight * combinedPartWeight * trimW;
      final partObs = Map<String, dynamic>.from(baseObs);
      partObs.addAll({
        'variantId': 'fullImage-${cand['id']}-t$trim',
        'weight': partWeight,
        'trimmedLeading': trim,
        'splitMethod': split['method'],
        'source': 'fullImageCombined',
      });
      intObs.putIfAbsent(intText, () => []).add(Map<String, dynamic>.from(partObs));
      decObs.putIfAbsent(decText, () => []).add(Map<String, dynamic>.from(partObs));
      pairObs.putIfAbsent(encodePair(intText, decText), () => []).add(Map<String, dynamic>.from(partObs));
    }
  }
  return {
    'intObs': intObs,
    'decObs': decObs,
    'pairObs': pairObs,
    'suppressed': suppressed,
    'reconciled': reconciled,
    'proposals': proposals,
    'stripContext': {
      'localized': localized,
      'localizationStatus': localizationStatus,
      'localizationConfidence': roundN(localizationConf, 4),
      'localizationReliable': reliable,
      'minLocalizationConfidence': dnum(stripCfg['minLocalizationConfidence'], 0.35),
      'minOverlap': minOverlap,
      'suppressOffStripReading': combine,
    },
  };
}

bool _isStandardReadingOption(Map<String, dynamic> option, int expectedInt, int expectedDec) {
  final intText = option['integerText'];
  final decText = option['fractionalText'];
  return intText is String &&
      intText.length == expectedInt &&
      decText is String &&
      decText.length == expectedDec;
}

Map<String, dynamic> _compactGroup(Map<String, dynamic> group) =>
    Map<String, dynamic>.from(group)..remove('observations');

Map<String, dynamic> resolveReadingV3(
    Map<String, dynamic>? recovery,
    List<Map<String, dynamic>> classifiedFull,
    Map<String, dynamic>? localization,
    int rotation,
    List<int> imageSize,
    Map<String, dynamic> cfg, {
    Map<String, dynamic>? orientation,
}) {
  final recCfg = asDynMap(cfg['recovery']);
  final sc = asDynMap(recCfg['scoring']);
  final policy = asDynMap(cfg['readingPolicyV3']);
  final rec = recovery ?? <String, dynamic>{};
  final geometry = rec['geometry'] is Map ? asDynMap(rec['geometry']) : null;
  final intObs = <String, List<Map<String, dynamic>>>{
    for (final g in ((rec['integerGroups'] as List?) ?? const []))
      sstr(asDynMap(g)['text']): [
        for (final o in (asDynMap(g)['observations'] as List? ?? const []))
          Map<String, dynamic>.from(asDynMap(o))
      ]
  };
  final decObs = <String, List<Map<String, dynamic>>>{
    for (final g in ((rec['decimalGroups'] as List?) ?? const []))
      sstr(asDynMap(g)['text']): [
        for (final o in (asDynMap(g)['observations'] as List? ?? const []))
          Map<String, dynamic>.from(asDynMap(o))
      ]
  };
  final pairObs = <String, List<Map<String, dynamic>>>{
    for (final p in ((rec['combinedPairs'] as List?) ?? const []))
      encodePair(sstr(asDynMap(p)['integerText']), sstr(asDynMap(p)['fractionalText'])): [
        for (final o in (asDynMap(p)['observations'] as List? ?? const []))
          Map<String, dynamic>.from(asDynMap(o))
      ]
  };
  final extracted =
      _extractFullImageObservations(classifiedFull, recovery, localization, cfg);
  for (final entry in (extracted['intObs'] as Map<String, List<Map<String, dynamic>>>).entries) {
    intObs.putIfAbsent(entry.key, () => []).addAll(entry.value);
  }
  for (final entry in (extracted['decObs'] as Map<String, List<Map<String, dynamic>>>).entries) {
    decObs.putIfAbsent(entry.key, () => []).addAll(entry.value);
  }
  for (final entry in (extracted['pairObs'] as Map<String, List<Map<String, dynamic>>>).entries) {
    pairObs.putIfAbsent(entry.key, () => []).addAll(entry.value);
  }
  final intGroups = _summarizeObservations(intObs, cfg, kBandInteger, geometry);
  final decGroups = _summarizeObservations(decObs, cfg, kBandDecimal, geometry);
  final pairs = _summarizePairs(pairObs, cfg, geometry);
  final intByText = {for (final g in intGroups) sstr(g['text']): g};
  final decByText = {for (final g in decGroups) sstr(g['text']): g};
  final pairByKey = {
    for (final p in pairs) encodePair(sstr(p['integerText']), sstr(p['fractionalText'])): p
  };
  final pairIntW = dnum(sc['pairIntWeight'], 0.55);
  final pairDecW = dnum(sc['pairDecWeight'], 0.45);
  final maxCombBonus = dnum(sc['maxCombinedBonus'], 0.18);
  final combBonusW = dnum(sc['combinedBonusWeight'], 0.20);
  final agreeBonus = dnum(sc['pairAgreementBonus'], 0.04);
  final intOnlyFactor = dnum(sc['intOnlyFactor'], 0.92);
  final combinedOnlyFactor = dnum(sc['combinedOnlyPartFactor'], 0.92);
  final maxIntDigits = inum(sc['maxIntegerDigits'], 8);
  final minIntDigits = inum(sc['minDigitsInteger'], 2);
  final maxDecDigits = inum(asDynMap(recCfg['split'])['maxDecimalDigits'], 4);
  final minDecDigits = inum(sc['minDigitsDecimal'], 1);
  final options = <Map<String, dynamic>>[];
  final keySet = <String>{...pairByKey.keys};
  for (final it in intByText.keys) {
    for (final dt in decByText.keys) {
      keySet.add(encodePair(it, dt));
    }
  }
  final keyPairs = keySet.map(decodePair).toList()
    ..sort((a, b) {
      final c = a.$1.compareTo(b.$1);
      return c != 0 ? c : a.$2.compareTo(b.$2);
    });
  for (final pair in keyPairs) {
    final intText = pair.$1, decText = pair.$2;
    final intG = intByText[intText];
    final decG = decByText[decText];
    final pairG = pairByKey[encodePair(intText, decText)];
    if (intText.length < minIntDigits || intText.length > maxIntDigits) continue;
    if (decText.length < minDecDigits || decText.length > maxDecDigits) continue;
    if (intG == null && decG == null && pairG == null) continue;
    final pairScore = pairG != null ? dnum(pairG['score']) : 0.0;
    final intScore = intG != null ? dnum(intG['score']) : pairScore * combinedOnlyFactor;
    final decScore = decG != null ? dnum(decG['score']) : pairScore * combinedOnlyFactor;
    if (pairG == null && intG == null) continue;
    if (pairG == null && decG == null) continue;
    var score = pairIntW * intScore + pairDecW * decScore;
    var combinedBonus = 0.0;
    var agreementBonus = 0.0;
    if (pairG != null) {
      combinedBonus = math.min(maxCombBonus, pairScore * combBonusW);
      score += combinedBonus;
      if (intG != null && decG != null) {
        agreementBonus = agreeBonus;
        score += agreementBonus;
      }
    }
    final boxes = <Map<String, double>>[];
    if (intG != null && intG['box'] is Map) {
      boxes.add(asDynMap(intG['box']).map((k, v) => MapEntry(k, dnum(v))));
    }
    if (decG != null && decG['box'] is Map) {
      boxes.add(asDynMap(decG['box']).map((k, v) => MapEntry(k, dnum(v))));
    }
    if (boxes.isEmpty && pairG != null && pairG['box'] is Map) {
      boxes.add(asDynMap(pairG['box']).map((k, v) => MapEntry(k, dnum(v))));
    }
    if (boxes.isEmpty && geometry != null) {
      boxes.add(asDynMap(geometry['intBand']).map((k, v) => MapEntry(k, dnum(v))));
      boxes.add(asDynMap(geometry['decBand']).map((k, v) => MapEntry(k, dnum(v))));
    }
    final box = boxes.length >= 2 ? unionBox(boxes[0], boxes[1]) : (boxes.isNotEmpty ? boxes.first : null);
    final sourceIds = <String>[];
    if (intG != null) sourceIds.add('recovery_integer:$intText');
    if (decG != null) sourceIds.add('recovery_decimal:$decText');
    if (pairG != null) sourceIds.add('combined_pair:$intText/$decText');
    final optionType = (intG != null && decG != null)
        ? 'integer_plus_fractional'
        : (pairG != null && (intG == null || decG == null)
            ? 'combined_token_split'
            : 'recovered_band_pair');
    final uncertainty = <String>[];
    if (pairG != null &&
        ((asDynMap(pairG)['trimmedLeadingCounts'] as List? ?? const []).any((t) => inum(t) > 0))) {
      uncertainty.add('leading_artifact_trim_used');
    }
    if (pairG != null && (intG == null || decG == null)) {
      uncertainty.add('combined_token_split_without_both_band_confirmations');
    }
    options.add({
      'optionType': optionType,
      'integerText': intText,
      'fractionalText': decText,
      'score': roundN(math.min(1.5, score), 4),
      'baseScore': roundN(pairIntW * intScore + pairDecW * decScore, 4),
      'intScore': roundN(intScore, 4),
      'decScore': roundN(decScore, 4),
      'combinedBonus': roundN(combinedBonus, 4),
      'agreementBonus': roundN(agreementBonus, 4),
      'candidateIds': sourceIds,
      'uncertaintyReasons': uncertainty,
      'box': box,
      'pairScore': roundN(pairScore, 4),
      'pairTrimmedLeadingCounts': pairG != null ? pairG['trimmedLeadingCounts'] : <int>[],
      'onStrip': true,
    });
  }
  for (final entry in intByText.entries) {
    final intText = entry.key;
    final intG = entry.value;
    if (intText.length < minIntDigits || intText.length > maxIntDigits) continue;
    final score = dnum(intG['score']) * intOnlyFactor;
    final box = intG['box'] is Map ? intG['box'] : (geometry != null ? geometry['intBand'] : null);
    options.add({
      'optionType': 'integer_only',
      'integerText': intText,
      'fractionalText': null,
      'score': roundN(score, 4),
      'baseScore': roundN(score, 4),
      'intScore': roundN(dnum(intG['score']), 4),
      'decScore': 0.0,
      'combinedBonus': 0.0,
      'agreementBonus': 0.0,
      'candidateIds': ['recovery_integer:$intText'],
      'uncertaintyReasons': ['integer_only_no_recovered_decimal'],
      'box': box,
      'pairScore': 0.0,
      'pairTrimmedLeadingCounts': <int>[],
      'onStrip': true,
    });
  }
  options.sort((a, b) {
    final c = dnum(b['score']).compareTo(dnum(a['score']));
    if (c != 0) return c;
    final la = sstr(a['integerText']).length + sstr(a['fractionalText']).length;
    final lb = sstr(b['integerText']).length + sstr(b['fractionalText']).length;
    if (la != lb) return lb.compareTo(la);
    final i = sstr(a['integerText']).compareTo(sstr(b['integerText']));
    if (i != 0) return i;
    return sstr(a['fractionalText']).compareTo(sstr(b['fractionalText']));
  });
  final result = <String, dynamic>{
    'status': kNotFound,
    'value': null,
    'integerPart': null,
    'fractionalPart': null,
    'boundingBox': null,
    'confidence': 0.0,
    'confidenceType': 'heuristic_not_calibrated',
    'reasons': <String>[],
    'alternatives': <Map<String, dynamic>>[],
    'selectedOption': null,
    'suppressedOffStripCandidates': extracted['suppressed'],
    'reconciledDuplicates': extracted['reconciled'],
    'stripContext': extracted['stripContext'],
    'integerGroups': [for (final g in intGroups) _compactGroup(g)],
    'decimalGroups': [for (final g in decGroups) _compactGroup(g)],
    'combinedPairs': [for (final p in pairs) _compactGroup(p)],
    'optionCount': options.length,
  };
  if (options.isEmpty) {
    result['reasons'] = ['NO_READING_CANDIDATES'];
    return result;
  }
  List<Map<String, dynamic>> altList(List<Map<String, dynamic>> opts) => [
        for (final o in opts.take(8))
          {
            'optionType': o['optionType'],
            'score': o['score'],
            'integerText': o['integerText'],
            'fractionalText': o['fractionalText'],
            'candidateIds': o['candidateIds'],
          }
      ];
  result['alternatives'] = altList(options);
  final expectedInt = inum(policy['expectedIntegerDigits'], 5);
  final expectedDec = inum(policy['expectedFractionalDigits'], 3);
  final requireStandard = bval(policy['requireStandardLayoutForDetected'], true);
  final detectedThreshold = dnum(sc['detectedScore'], 0.62);
  final uncertainThreshold = dnum(sc['uncertainScore'], 0.35);
  bool standard(Map<String, dynamic> o) => _isStandardReadingOption(o, expectedInt, expectedDec);
  final top = options.first;
  final competitorPool = standard(top)
      ? [for (final o in options) if (!identical(o, top) && standard(o)) o]
      : [for (final o in options) if (!identical(o, top)) o];
  Map<String, dynamic>? runner;
  for (final o in competitorPool) {
    if (o['integerText'] != top['integerText'] || o['fractionalText'] != top['fractionalText']) {
      runner = o;
      break;
    }
  }
  final ambiguityGap = dnum(sc['ambiguityGap'], 0.012);
  final ambiguous = runner != null && (dnum(top['score']) - dnum(runner['score'])) < ambiguityGap;
  final policyReasons = <String>[];
  if (orientation != null && bval(policy['enabled'], true)) {
    final scores = orientation['hypothesisScores'];
    if (orientation['ambiguous'] == true) {
      policyReasons.add('ORIENTATION_AMBIGUOUS');
    } else if (scores is Map && scores.length > 1) {
      final diff = orientation['scoreDifference'];
      if (diff != null && dnum(diff) < dnum(policy['minOrientationMarginForDetected'], 0.03)) {
        policyReasons.add('ORIENTATION_LOW_MARGIN');
      }
    }
  }
  if (bval(policy['enabled'], true)) {
    final locStatus = sstr(localization?['status'], 'NOT_FOUND');
    final locConf = dnum(localization?['confidence']);
    final allowedStatuses =
        ((policy['detectedLocalizationStatuses'] as List?) ?? const ['LOCALIZED'])
            .map((e) => e.toString())
            .toSet();
    if (!allowedStatuses.contains(locStatus)) {
      policyReasons.add(locStatus == 'NOT_FOUND' ? 'LOCALIZATION_NOT_FOUND' : 'LOCALIZATION_$locStatus');
    } else if (locConf < dnum(policy['minLocalizationConfidenceForDetected'], 0.35)) {
      policyReasons.add('LOCALIZATION_CONFIDENCE_BELOW_THRESHOLD');
    }
    final yearRange = (policy['rejectYearLikeIntegerRange'] as List?) ?? const [1300, 1499];
    final topInt = sstr(top['integerText']);
    if (yearRange.length == 2 &&
        topInt.length == 4 &&
        RegExp(r'^\d{4}$').hasMatch(topInt)) {
      final year = int.parse(topInt);
      if (year >= inum(yearRange[0]) && year <= inum(yearRange[1])) {
        policyReasons.add('LIKELY_PRINTED_YEAR');
      }
    }
    if (requireStandard && !standard(top)) {
      policyReasons.add('NON_STANDARD_DIGIT_LAYOUT');
    }
  }
  var confidence = clip01(dnum(top['score']));
  if (ambiguous) confidence *= 0.6;
  if (policyReasons.isNotEmpty) {
    confidence = math.min(confidence, dnum(policy['policyRejectConfidenceCap'], 0.5));
  }
  result['confidence'] = roundN(confidence, 4);
  result['selectedOption'] = {
    'optionType': top['optionType'],
    'integerText': top['integerText'],
    'fractionalText': top['fractionalText'],
    'score': top['score'],
    'intScore': top['intScore'],
    'decScore': top['decScore'],
    'combinedBonus': top['combinedBonus'],
    'agreementBonus': top['agreementBonus'],
    'candidateIds': top['candidateIds'],
    'uncertaintyReasons': top['uncertaintyReasons'],
    'pairScore': top['pairScore'],
    'pairTrimmedLeadingCounts': top['pairTrimmedLeadingCounts'],
    'standardLayout': standard(top),
  };
  result['policyReasons'] = policyReasons;
  result['boundingBox'] =
      top['box'] is Map ? boxToList(asDynMap(top['box'])) : null;
  if (dnum(top['score']) < uncertainThreshold) {
    result['status'] = kNotFound;
    result['reasons'] = ['READING_CANDIDATES_BELOW_UNCERTAIN_THRESHOLD'];
    result['boundingBox'] = null;
    return result;
  }
  final reasons = <String>[];
  if (ambiguous) reasons.add('AMBIGUOUS_READING_CANDIDATES');
  reasons.addAll(policyReasons);
  if (dnum(top['score']) < detectedThreshold) {
    reasons.add('READING_SCORE_BELOW_DETECTED_THRESHOLD');
  }
  if (reasons.isNotEmpty) {
    result['status'] = kUncertain;
    result['reasons'] = reasons;
    return result;
  }
  result['status'] = kDetected;
  result['integerPart'] = top['integerText'];
  result['fractionalPart'] = top['fractionalText'];
  result['value'] = top['fractionalText'] != null
      ? '${top['integerText']}.${top['fractionalText']}'
      : sstr(top['integerText']);
  result['reasons'] = ['RANKED_TOP_RECOVERY_PAIR_WITH_CLEAR_MARGIN'];
  return result;
}

double bestRecoveryPlausibility(Map<String, dynamic>? recovery, Map<String, dynamic> cfg) {
  if (recovery == null) return 0.0;
  final intGroups = (recovery['integerGroups'] as List?) ?? const [];
  final decGroups = (recovery['decimalGroups'] as List?) ?? const [];
  final pairs = (recovery['combinedPairs'] as List?) ?? const [];
  final sc = asDynMap(asDynMap(cfg['recovery'])['scoring']);
  final pairIntW = dnum(sc['pairIntWeight'], 0.55);
  final pairDecW = dnum(sc['pairDecWeight'], 0.45);
  final maxCombBonus = dnum(sc['maxCombinedBonus'], 0.18);
  final combBonusW = dnum(sc['combinedBonusWeight'], 0.20);
  final agreeBonus = dnum(sc['pairAgreementBonus'], 0.04);
  final pairByKey = {
    for (final p in pairs)
      encodePair(sstr(asDynMap(p)['integerText']), sstr(asDynMap(p)['fractionalText'])): asDynMap(p)
  };
  final intByText = {for (final g in intGroups) sstr(asDynMap(g)['text']): asDynMap(g)};
  final decByText = {for (final g in decGroups) sstr(asDynMap(g)['text']): asDynMap(g)};
  var best = 0.0;
  final keys = <String>{...pairByKey.keys};
  for (final it in intByText.keys) {
    for (final dt in decByText.keys) {
      keys.add(encodePair(it, dt));
    }
  }
  for (final key in keys) {
    final p = decodePair(key);
    final ig = intByText[p.$1], dg = decByText[p.$2], pg = pairByKey[key];
    final ps = pg != null ? dnum(pg['score']) : 0.0;
    final ins = ig != null ? dnum(ig['score']) : ps * dnum(sc['combinedOnlyPartFactor'], 0.92);
    final des = dg != null ? dnum(dg['score']) : ps * dnum(sc['combinedOnlyPartFactor'], 0.92);
    var val = pairIntW * ins + pairDecW * des;
    if (pg != null) {
      val += math.min(maxCombBonus, ps * combBonusW);
      if (ig != null && dg != null) val += agreeBonus;
    }
    best = math.max(best, val);
  }
  if (keys.isEmpty && intGroups.isNotEmpty) {
    final maxInt = intGroups.map((g) => dnum(asDynMap(g)['score'])).reduce(math.max);
    best = math.max(best, maxInt * dnum(sc['intOnlyFactor'], 0.92));
  }
  return roundN(clip01(best), 4);
}

// ---------------------------------------------------------------------------
// Serial v3 policy
// ---------------------------------------------------------------------------

Map<String, dynamic> normalizeSerialValue(Object? rawValue, Map<String, dynamic> cfg) {
  final policy = asDynMap(cfg['serialPolicyV3']);
  final expectedDigits = inum(policy['expectedDigits'], 14);
  final text = sstr(rawValue).trim();
  if (text.isEmpty) {
    return {
      'ok': false,
      'value': null,
      'prefixStripped': false,
      'reason': 'empty_serial_value',
    };
  }
  if (RegExp(r'^\d+$').hasMatch(text) && text.length == expectedDigits) {
    return {
      'ok': true,
      'value': text,
      'prefixStripped': false,
      'reason': 'exact_expected_pattern',
    };
  }
  if (bval(policy['stripLeadingNoisePrefix'], true)) {
    final maxPrefix = inum(policy['maxPrefixNoiseChars'], 8);
    final m = RegExp('^([^\\d]{1,$maxPrefix})(\\d{$expectedDigits})\$').firstMatch(text);
    if (m != null) {
      return {
        'ok': true,
        'value': m.group(2),
        'prefixStripped': true,
        'reason': 'leading_label_noise_stripped',
      };
    }
  }
  return {
    'ok': false,
    'value': null,
    'prefixStripped': false,
    'reason': 'serial_value_failed_expected_pattern',
  };
}

Map<String, dynamic> resolveSerialV3(
    List<Map<String, dynamic>> classifiedFull,
    Map<String, dynamic> reading,
    List<int> imageSize,
    int rotation,
    Map<String, dynamic> cfg,
    Map<String, dynamic> v1Serial) {
  final policy = asDynMap(cfg['serialPolicyV3']);
  if (!bval(policy['enabled'], true)) return v1Serial;
  final minBase = dnum(policy['minBaseScoreForCandidate'], 0.30);
  final patternBonus = dnum(policy['patternBonus'], 0.15);
  final minDetected = dnum(policy['minAdjustedScoreForDetected'], 0.50);
  final prefixPenalty = dnum(policy['prefixStrippedPenalty'], 0.05);
  final ambiguityGap = dnum(asDynMap(cfg['resolver'])['serialAmbiguityGap'], 0.07);
  final readingBox = boxFromList(reading['boundingBox']);
  final scored = <Map<String, dynamic>>[];
  final invalid = <Map<String, dynamic>>[];
  for (final cand in classifiedFull) {
    final serial = asDynMap(asDynMap(cand['classification'])['serialNumber']);
    if (serial['eligible'] != true) continue;
    final baseScore = dnum(serial['score']);
    if (baseScore < minBase) continue;
    final rawValue = serial['valueCandidate'];
    final norm = normalizeSerialValue(rawValue, cfg);
    if (norm['ok'] != true) {
      invalid.add({
        'candidateId': cand['id'],
        'rawValue': rawValue,
        'baseScore': roundN(baseScore, 4),
        'reason': norm['reason'],
      });
      continue;
    }
    final box = asDynMap(cand['boundingBox']).map((k, v) => MapEntry(k, dnum(v)));
    final label = asDynMap(serial['labelEvidence']);
    final hasKeyword = label['sameBox'] != null || label['nearby'] != null;
    if (readingBox != null && iouBox(box, readingBox) > 0.5 && !hasKeyword) {
      invalid.add({
        'candidateId': cand['id'],
        'rawValue': rawValue,
        'baseScore': roundN(baseScore, 4),
        'reason': 'overlaps_selected_meter_reading',
      });
      continue;
    }
    var adjusted =
        baseScore + patternBonus - (norm['prefixStripped'] == true ? prefixPenalty : 0.0);
    adjusted = clip01(adjusted);
    scored.add({
      'candidateId': cand['id'],
      'value': norm['value'],
      'score': roundN(adjusted, 4),
      'baseScore': roundN(baseScore, 4),
      'box': box,
      'rawValue': rawValue,
      'prefixStripped': norm['prefixStripped'] == true,
      'hasKeyword': hasKeyword,
    });
  }
  scored.sort((a, b) {
    final c = dnum(b['score']).compareTo(dnum(a['score']));
    if (c != 0) return c;
    return sstr(a['candidateId']).compareTo(sstr(b['candidateId']));
  });
  final result = <String, dynamic>{
    'status': kNotFound,
    'value': null,
    'boundingBox': null,
    'confidence': 0.0,
    'confidenceType': 'heuristic_not_calibrated',
    'reasons': <String>[],
    'alternatives': [
      for (final s in scored.take(5))
        {'candidateId': s['candidateId'], 'score': s['score'], 'value': s['value']}
    ],
    'rejectedCandidates': invalid,
    'selectedCandidateId': null,
    'policy': {
      'expectedPattern': '^${inum(policy['expectedDigits'], 14)} digits\$',
      'validatedCandidateCount': scored.length,
      'rejectedCandidateCount': invalid.length,
    },
  };
  if (scored.isEmpty) {
    if (v1Serial['status'] == kDetected && bval(policy['setUncertainOnPatternFailure'], true)) {
      result.addAll({
        'status': kUncertain,
        'value': null,
        'boundingBox': v1Serial['boundingBox'],
        'confidence': roundN(math.min(0.5, dnum(v1Serial['confidence']) * 0.5), 4),
        'reasons': ['SERIAL_VALUE_FAILED_PATTERN_VALIDATION'],
        'selectedCandidateId': v1Serial['selectedCandidateId'],
      });
      return result;
    }
    return v1Serial;
  }
  final top = scored.first;
  Map<String, dynamic>? runner;
  for (final s in scored.skip(1)) {
    if (iouBox(asDynMap(s['box']), asDynMap(top['box'])) < 0.5 && s['value'] != top['value']) {
      runner = s;
      break;
    }
  }
  final ambiguous =
      runner != null && (dnum(top['score']) - dnum(runner['score'])) < ambiguityGap;
  final confidence = dnum(top['score']) * (ambiguous ? 0.6 : 1.0);
  result['confidence'] = roundN(clip01(confidence), 4);
  result['boundingBox'] = boxToList(asDynMap(top['box']));
  result['selectedCandidateId'] = top['candidateId'];
  if (ambiguous) {
    result['status'] = kUncertain;
    result['reasons'] = ['AMBIGUOUS_SERIAL_CANDIDATES'];
    return result;
  }
  if (dnum(top['score']) < minDetected) {
    result['status'] = kUncertain;
    result['reasons'] = ['SERIAL_SCORE_BELOW_DETECTED_THRESHOLD'];
    return result;
  }
  final reasons = ['VALIDATED_14_DIGIT_SERIAL_PATTERN'];
  if (top['prefixStripped'] == true) reasons.add('SERIAL_PREFIX_NOISE_STRIPPED');
  result['status'] = kDetected;
  result['value'] = top['value'];
  result['reasons'] = reasons;
  return result;
}
