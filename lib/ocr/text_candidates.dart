// Port of ocr_first/text_candidates.py, classify.py, resolver.py (reading/serial)
// plus the small orientation.py mapping helpers. Pure Dart, no ground truth.
import 'dart:math' as math;

import 'common.dart';
import 'image_utils.dart';

String foldUnicode(String text) {
  final out = StringBuffer();
  for (final r in text.runes) {
    if (r >= 0x06F0 && r <= 0x06F9) {
      out.writeCharCode(0x30 + (r - 0x06F0));
    } else if (r >= 0x0660 && r <= 0x0669) {
      out.writeCharCode(0x30 + (r - 0x0660));
    } else if (r >= 0xFF01 && r <= 0xFF5E) {
      out.writeCharCode(0x21 + (r - 0xFF01));
    } else {
      out.writeCharCode(r);
    }
  }
  return out.toString();
}

bool _isAsciiDigit(int r) => r >= 0x30 && r <= 0x39;
bool _isAsciiAlpha(int r) => (r >= 0x41 && r <= 0x5A) || (r >= 0x61 && r <= 0x7A);
bool _isAsciiAlnum(int r) => _isAsciiDigit(r) || _isAsciiAlpha(r);
bool _isSpaceRune(int r) =>
    r == 0x20 || (r >= 0x09 && r <= 0x0D) || r == 0xA0 || r == 0x3000 || r == 0x2000;

final RegExp _whiteSpaceRe = RegExp(r'\s+');

int runeLen(String s) => s.runes.length;

mixin _ScoreMixin {
  double value = 0.0;
  final Map<String, double> contributions = {};
  final List<String> matched = [];
  final List<String> rejected = [];

  void addScore(String name, double points, String rule) {
    contributions[name] = roundN(points, 4);
    value += points;
    if (points > 0) {
      matched.add(rule);
    } else if (points < 0) {
      rejected.add(rule);
    }
  }

  Map<String, dynamic> asDict() => {
        'score': roundN(clip01(value), 4),
        'rawScoreBeforeClamp': roundN(value, 4),
        'featureContributions': Map<String, double>.from(contributions),
        'matchedRules': List<String>.from(matched),
        'rejectedRules': List<String>.from(rejected),
      };
}

class _ScoreAcc with _ScoreMixin {}

Map<String, dynamic> normalizeToken(String text, Map<String, dynamic> cfg) {
  final tcfg = asDynMap(cfg['text']);
  final lookalikeMap = asDynMap(tcfg['lookalikeMap']);
  final folded = foldUnicode(text);
  final compact = folded.replaceAll(_whiteSpaceRe, '');
  final runes = compact.runes.toList();
  var realDigits = 0;
  var lookalikes = 0;
  for (final r in runes) {
    if (_isAsciiDigit(r)) {
      realDigits++;
    } else if (lookalikeMap.containsKey(String.fromCharCode(r))) {
      lookalikes++;
    }
  }
  final digitShare = (realDigits + lookalikes) / math.max(1, runes.length);
  final numericLike = digitShare >= dnum(tcfg['lookalikeMinDigitShare']) &&
      runes.isNotEmpty &&
      (realDigits + lookalikes) >= 1;
  var normalized = compact;
  final lookalikeApplied = <Map<String, dynamic>>[];
  if (numericLike && realDigits >= inum(tcfg['lookalikeMinRealDigits']) && lookalikes > 0) {
    final chars = <String>[];
    for (var index = 0; index < runes.length; index++) {
      final ch = String.fromCharCode(runes[index]);
      if (lookalikeMap.containsKey(ch)) {
        final mapped = sstr(lookalikeMap[ch]);
        chars.add(mapped);
        lookalikeApplied.add({'index': index, 'from': ch, 'to': mapped});
      } else {
        chars.add(ch);
      }
    }
    normalized = chars.join();
  }
  final digits = String.fromCharCodes(
      normalized.runes.where(_isAsciiDigit)); // normalized digits are ASCII 0-9
  final alpha = String.fromCharCodes(
      compact.runes.where((r) => _isAsciiAlpha(r)));
  final alnum = StringBuffer();
  for (final r in compact.runes) {
    if (_isAsciiAlnum(r)) {
      alnum.writeCharCode(r);
    } else if (r > 0x7F && !_isSpaceRune(r)) {
      // Unicode letters (e.g. Persian serial labels) count as alphanumeric.
      alnum.writeCharCode(r);
    }
  }
  final numericChars = numericLike
      ? normalized.runes
          .where((r) => _isAsciiDigit(r) || '.,-/'.codeUnits.contains(r))
          .length
      : realDigits;
  return {
    'foldedText': folded,
    'compactText': compact,
    'normalizedText': normalized,
    'digits': digits,
    'alphaCount': alpha.runes.length,
    'alnumText': alnum.toString(),
    'digitCount': digits.length,
    'numericLike': numericLike,
    'numericRatio': roundN(numericChars / math.max(1, runes.length), 4),
    'lookalikeApplied': lookalikeApplied,
    'unicodeChanged': folded != text,
  };
}

Map<String, dynamic> colorEvidence(BgrImage img, Map box) {
  final w = img.width, h = img.height;
  final x0 = math.max(0, dnum(box['x']).floor());
  final y0 = math.max(0, dnum(box['y']).floor());
  final x1 = math.min(w, (dnum(box['x']) + dnum(box['width'])).ceil());
  final y1 = math.min(h, (dnum(box['y']) + dnum(box['height'])).ceil());
  if (x1 <= x0 || y1 <= y0) {
    return {
      'redFraction': 0.0,
      'darkFraction': 0.0,
      'lightFraction': 0.0,
      'meanLuma': 0.0,
      'redOnLeft': false,
      'redColumnFraction': 0.0,
      'sampleArea': 0,
    };
  }
  final rw = x1 - x0;
  final rh = y1 - y0;
  final total = rw * rh;
  var redCount = 0;
  var darkCount = 0;
  var lightCount = 0;
  var lumaSum = 0.0;
  final colRed = List<int>.filled(rw, 0);
  final bytes = img.bytes;
  for (var y = y0; y < y1; y++) {
    var idx = (y * w + x0) * 3;
    for (var x = 0; x < rw; x++, idx += 3) {
      final b = bytes[idx], g = bytes[idx + 1], r = bytes[idx + 2];
      final gray = ((b * 114 + g * 587 + r * 299) / 1000.0).round();
      lumaSum += gray;
      if (gray < 90) darkCount++;
      if (gray >= 150) lightCount++;
      if (r > g + 15 && r > b + 10 && r > 60) {
        redCount++;
        colRed[x]++;
      }
    }
  }
  final redCols = <int>[];
  for (var x = 0; x < rw; x++) {
    if (colRed[x] / rh >= 0.5) redCols.add(x);
  }
  double redWidthFraction = 0.0;
  var redOnLeft = false;
  if (redCols.isNotEmpty) {
    final first = redCols.first;
    final sustained = redCols.where((c) => c >= first).toList();
    final mn = sustained.first;
    final mx = sustained.last;
    redWidthFraction = (mx - mn + 1) / math.max(1, rw);
    redOnLeft = ((mn + mx) / 2.0) < (rw / 2.0);
  }
  return {
    'redFraction': roundN(redCount / total, 4),
    'darkFraction': roundN(darkCount / total, 4),
    'lightFraction': roundN(lightCount / total, 4),
    'meanLuma': roundN(lumaSum / total, 2),
    'redOnLeft': redOnLeft,
    'redColumnFraction': roundN(redWidthFraction, 4),
    'sampleArea': total,
  };
}

Map<String, dynamic> colorEvidenceFromChildren(List<Map<String, dynamic>> children) {
  var total = 0;
  for (final c in children) {
    total += math.max(1, inum(asDynMap(asDynMap(c['evidence'])['color'])['sampleArea'], 1));
  }
  final out = <String, dynamic>{};
  for (final key in [
    'redFraction',
    'darkFraction',
    'lightFraction',
    'meanLuma',
    'redColumnFraction'
  ]) {
    var sum = 0.0;
    for (final c in children) {
      final color = asDynMap(asDynMap(c['evidence'])['color']);
      sum += dnum(color[key]) * math.max(1, inum(color['sampleArea'], 1));
    }
    out[key] = roundN(sum / math.max(1, total), 4);
  }
  out['redOnLeft'] =
      dnum(0) == 0 && (asDynMap(asDynMap(children.first['evidence'])['color'])['redOnLeft'] == true);
  out['sampleArea'] = total;
  return out;
}

List<List<double>> mapPolygonToOriginal(
    List<List<double>> polygon, int rotation, int width, int height) {
  final out = <List<double>>[];
  for (final p in polygon) {
    double nx, ny;
    if (rotation == 0) {
      nx = p[0];
      ny = p[1];
    } else if (rotation == 180) {
      nx = (width - 1) - p[0];
      ny = (height - 1) - p[1];
    } else {
      throw ArgumentError('unsupported rotation hypothesis: $rotation');
    }
    out.add([
      nx.clamp(0.0, (width - 1).toDouble()),
      ny.clamp(0.0, (height - 1).toDouble()),
    ]);
  }
  return out;
}

({List<List<double>> polygon, Map<String, double> bbox}) mapBoxToOriginal(
    List<List<double>> polygon, int rotation, int width, int height) {
  final mapped = mapPolygonToOriginal(polygon, rotation, width, height);
  var minX = mapped.first[0], maxX = mapped.first[0];
  var minY = mapped.first[1], maxY = mapped.first[1];
  for (final p in mapped.skip(1)) {
    minX = math.min(minX, p[0]);
    maxX = math.max(maxX, p[0]);
    minY = math.min(minY, p[1]);
    maxY = math.max(maxY, p[1]);
  }
  return (
    polygon: mapped,
    bbox: rbox(minX, minY, maxX - minX, maxY - minY),
  );
}

double _polygonAngle(List<List<double>> polygon) {
  if (polygon.length < 2) return 0.0;
  final dx = polygon[1][0] - polygon[0][0];
  final dy = polygon[1][1] - polygon[0][1];
  return math.atan2(dy, dx) * 180.0 / math.pi;
}

Map<String, dynamic> buildCandidates(
    List<Map<String, dynamic>> rawBoxes, int rotation, BgrImage imageBgr, Map<String, dynamic> cfg,
    {Map<String, dynamic>? provenance}) {
  final h = imageBgr.height;
  final w = imageBgr.width;
  final items = <Map<String, dynamic>>[];
  var idx = 0;
  for (final box in rawBoxes) {
    final polygonIn = (box['polygon'] as List)
        .map((p) => [dnum((p as List)[0]), dnum(p[1])])
        .toList();
    final mapped = mapBoxToOriginal(polygonIn, rotation, w, h);
    final bbox = roundBox(mapped.bbox, 2);
    final text = sstr(box['text']);
    final norm = normalizeToken(text, cfg);
    final color = colorEvidence(imageBgr, mapped.bbox);
    final id = 'h$rotation-b${idx.toString().padLeft(3, '0')}';
    items.add({
      'id': id,
      'kind': 'single',
      'hypothesisRotation': rotation,
      'rawText': text,
      'text': norm['compactText'],
      'normalizedText': norm['normalizedText'],
      'digits': norm['digits'],
      'digitCount': norm['digitCount'],
      'alphaCount': norm['alphaCount'],
      'alnumText': norm['alnumText'],
      'numericLike': norm['numericLike'],
      'numericRatio': norm['numericRatio'],
      'lookalikeApplied': norm['lookalikeApplied'],
      'unicodeChanged': norm['unicodeChanged'],
      'confidence': roundN(dnum(box['recConfidence']), 4),
      'detectionConfidence': roundN(dnum(box['detConfidence']), 4),
      'polygon': mapped.polygon,
      'boundingBox': bbox,
      'angleDeg': roundN(_polygonAngle(mapped.polygon), 2),
      'coordinateSpace': 'ORIGINAL_FRAME',
      'childIds': [id],
      'groupingRationale': null,
      'evidence': {'color': color},
      'provenance': {
        'hypothesisRotation': rotation,
        'rawPolygonInHypothesisFrame': polygonIn,
        'rawText': text,
        'ocrModel': provenance?['model'],
        'preprocessingRoute': provenance?['preprocessingRoute'] ?? 'identity',
        'mapping': 'ORIGINAL_FRAME',
      },
    });
    idx++;
  }
  _sortItems(items);
  for (var i = 0; i < items.length; i++) {
    items[i]['readingOrderIndex'] = i;
  }
  return {'items': items, 'rotation': rotation, 'rawCount': rawBoxes.length};
}

int _itemSortCmp(Map<String, dynamic> a, Map<String, dynamic> b) {
  final ba = asDynMap(a['boundingBox']);
  final bb = asDynMap(b['boundingBox']);
  final ya = (dnum(ba['y']) / 8.0).round();
  final yb = (dnum(bb['y']) / 8.0).round();
  if (ya != yb) return ya.compareTo(yb);
  final xc = dnum(ba['x']).compareTo(dnum(bb['x']));
  if (xc != 0) return xc;
  return sstr(a['id']).compareTo(sstr(b['id']));
}

void _sortItems(List<Map<String, dynamic>> items) {
  final indexed = [for (var i = 0; i < items.length; i++) (i, items[i])];
  indexed.sort((a, b) {
    final c = _itemSortCmp(a.$2, b.$2);
    return c != 0 ? c : a.$1.compareTo(b.$1);
  });
  items
    ..clear()
    ..addAll(indexed.map((e) => e.$2));
}

({List<Map<String, dynamic>> kept, List<Map<String, dynamic>> duplicates}) removeDuplicates(
    List<Map<String, dynamic>> items, Map<String, dynamic> cfg) {
  final threshold = dnum(asDynMap(cfg['grouping'])['duplicateIouThreshold']);
  final ordered = [for (var i = 0; i < items.length; i++) (i, items[i])];
  ordered.sort((a, b) {
    final c = dnum(b.$2['confidence']).compareTo(dnum(a.$2['confidence']));
    return c != 0 ? c : a.$1.compareTo(b.$1);
  });
  final kept = <Map<String, dynamic>>[];
  final duplicates = <Map<String, dynamic>>[];
  for (final entry in ordered) {
    final item = entry.$2;
    Map<String, dynamic>? match;
    for (final candidate in kept) {
      if (iouBox(asDynMap(candidate['boundingBox']), asDynMap(item['boundingBox'])) < threshold) {
        continue;
      }
      if (candidate['normalizedText'] == item['normalizedText']) {
        match = candidate;
        break;
      }
    }
    if (match == null) {
      kept.add(item);
      continue;
    }
    duplicates.add({
      'keptId': match['id'],
      'duplicateId': item['id'],
      'text': item['rawText'],
      'normalizedText': item['normalizedText'],
      'confidence': item['confidence'],
      'reason': 'same_normalized_text_and_overlapping_box',
    });
    final merged = (match['mergedDuplicates'] as List?) ?? <Map<String, dynamic>>[];
    merged.add({
      'id': item['id'],
      'rawText': item['rawText'],
      'confidence': item['confidence'],
      'polygon': item['polygon'],
    });
    match['mergedDuplicates'] = merged;
    final childIds = <String>{
      ...stringList(match['childIds']),
      ...stringList(item['childIds'])
    }.toList()
      ..sort();
    match['childIds'] = childIds;
  }
  _sortItems(kept);
  return (kept: kept, duplicates: duplicates);
}

double _angleDifference(Map<String, dynamic> a, Map<String, dynamic> b) {
  final diff = (dnum(a['angleDeg']) - dnum(b['angleDeg'])).abs() % 180.0;
  return math.min(diff, 180.0 - diff);
}

({bool ok, List<String> reasons}) canGroup(
    Map<String, dynamic> a, Map<String, dynamic> b, Map<String, dynamic> cfg) {
  final g = asDynMap(cfg['grouping']);
  final reasons = <String>[];
  final ba = asDynMap(a['boundingBox']);
  final bb = asDynMap(b['boundingBox']);
  final overlap = verticalOverlapRatio(ba, bb);
  final heightRatio =
      math.max(dnum(ba['height']), dnum(bb['height'])) / math.max(1e-6, math.min(dnum(ba['height']), dnum(bb['height'])));
  final avgH = (dnum(ba['height']) + dnum(bb['height'])) / 2.0;
  final gap = horizontalGap(ba, bb);
  final angle = _angleDifference(a, b);
  var ok = true;
  if (overlap < dnum(g['minVerticalOverlap'])) {
    ok = false;
    reasons.add('vertical_overlap ${overlap.toStringAsFixed(2)} < ${g['minVerticalOverlap']}');
  }
  if (heightRatio > dnum(g['maxHeightRatio'])) {
    ok = false;
    reasons.add('height_ratio ${heightRatio.toStringAsFixed(2)} > ${g['maxHeightRatio']}');
  }
  if (gap > dnum(g['maxGapHeightFactor']) * avgH) {
    ok = false;
    reasons.add('gap ${gap.toStringAsFixed(1)} > ${g['maxGapHeightFactor']} x height');
  }
  if (gap < dnum(g['minOverlapHeightFactor']) * avgH) {
    ok = false;
    reasons.add('boxes overlap too much (gap ${gap.toStringAsFixed(1)})');
  }
  if (angle > dnum(g['maxLineAngleDeg'])) {
    ok = false;
    reasons.add('angle difference ${angle.toStringAsFixed(1)} > ${g['maxLineAngleDeg']}');
  }
  return (ok: ok, reasons: reasons);
}

class _UnionFind {
  _UnionFind(int n) : parent = List<int>.generate(n, (i) => i);
  final List<int> parent;
  int find(int x) {
    while (parent[x] != x) {
      parent[x] = parent[parent[x]];
      x = parent[x];
    }
    return x;
  }

  void union(int a, int b) {
    final ra = find(a), rb = find(b);
    if (ra != rb) parent[rb] = ra;
  }
}

Map<String, dynamic> groupCandidates(
    List<Map<String, dynamic>> items, int rotation, Map<String, dynamic> cfg) {
  final numericIndices = <int>[
    for (var i = 0; i < items.length; i++)
      if (items[i]['numericLike'] == true) i
  ];
  final labels = [for (final it in items) if (it['numericLike'] != true) it];
  final uf = _UnionFind(items.length);
  final decisions = <Map<String, dynamic>>[];
  final groupedIds = <int>{};
  final maxGapFactor = dnum(asDynMap(cfg['grouping'])['maxGapHeightFactor']);
  for (var ai = 0; ai < numericIndices.length; ai++) {
    for (var bi = ai + 1; bi < numericIndices.length; bi++) {
      final i = numericIndices[ai], j = numericIndices[bi];
      final a = items[i], b = items[j];
      var cg = canGroup(a, b, cfg);
      final ba = asDynMap(a['boundingBox']);
      final bb = asDynMap(b['boundingBox']);
      final avgH = (dnum(ba['height']) + dnum(bb['height'])) / 2.0;
      if (cg.ok) {
        final pair = [a, b]..sort((x, y) => dnum(asDynMap(x['boundingBox'])['x'])
            .compareTo(dnum(asDynMap(y['boundingBox'])['x'])));
        final left = pair[0], right = pair[1];
        final lbox = asDynMap(left['boundingBox']);
        final rbox = asDynMap(right['boundingBox']);
        final lx1 = dnum(lbox['x']) + dnum(lbox['width']);
        final rx0 = dnum(rbox['x']);
        for (final label in labels) {
          final lb = asDynMap(label['boundingBox']);
          final lcx = dnum(lb['x']) + dnum(lb['width']) / 2.0;
          if (lx1 <= lcx && lcx <= rx0 && verticalOverlapRatio(lb, lbox) >= 0.5) {
            cg = (ok: false, reasons: [...cg.reasons, 'blocked_by_label ${label['id']}']);
            break;
          }
        }
      }
      final gap = horizontalGap(ba, bb);
      if (cg.ok && gap <= maxGapFactor * avgH) {
        uf.union(i, j);
      } else if (!cg.ok && gap.abs() <= 2.0 * avgH) {
        decisions.add({
          'a': a['id'],
          'b': b['id'],
          'grouped': false,
          'reasons': cg.reasons,
        });
      }
    }
  }
  final clusters = <int, List<int>>{};
  for (final i in numericIndices) {
    clusters.putIfAbsent(uf.find(i), () => <int>[]).add(i);
  }
  final outCandidates = <Map<String, dynamic>>[];
  var groupIndex = 0;
  for (final members in clusters.values) {
    if (members.length == 1) continue;
    final membersSorted = [...members]
      ..sort((x, y) {
        final cmp = dnum(asDynMap(items[x]['boundingBox'])['x'])
            .compareTo(dnum(asDynMap(items[y]['boundingBox'])['x']));
        if (cmp == 0) return x.compareTo(y);
        return rotation == 180 ? -cmp : cmp;
      });
    final children = [for (final k in membersSorted) items[k]];
    var x0 = double.infinity, y0 = double.infinity, x1 = -double.infinity, y1 = -double.infinity;
    for (final c in children) {
      final cb = asDynMap(c['boundingBox']);
      x0 = math.min(x0, dnum(cb['x']));
      y0 = math.min(y0, dnum(cb['y']));
      x1 = math.max(x1, dnum(cb['x']) + dnum(cb['width']));
      y1 = math.max(y1, dnum(cb['y']) + dnum(cb['height']));
    }
    final combinedText = children.map((c) => sstr(c['normalizedText'])).join();
    var weightSum = 0;
    var confSum = 0.0;
    var detSum = 0.0;
    var ratioWeighted = 0.0;
    var digitCountSum = 0;
    var alphaSum = 0;
    for (final c in children) {
      final w = math.max(1, runeLen(sstr(c['normalizedText'])));
      weightSum += w;
      confSum += dnum(c['confidence']) * w;
      detSum += dnum(c['detectionConfidence']);
      digitCountSum += inum(c['digitCount']);
      alphaSum += inum(c['alphaCount']);
      ratioWeighted += dnum(c['numericRatio']) * inum(c['digitCount']);
    }
    final polygon = [
      [x0, y0],
      [x1, y0],
      [x1, y1],
      [x0, y1],
    ];
    final gaps = <double>[];
    for (var k = 0; k < children.length - 1; k++) {
      gaps.add(roundN(
          horizontalGap(asDynMap(children[k]['boundingBox']), asDynMap(children[k + 1]['boundingBox'])),
          2));
    }
    final item = {
      'id': 'h$rotation-g${groupIndex.toString().padLeft(3, '0')}',
      'kind': 'group',
      'hypothesisRotation': rotation,
      'rawText': children.map((c) => sstr(c['rawText'])).join(' | '),
      'text': combinedText,
      'normalizedText': combinedText,
      'digits': children.map((c) => sstr(c['digits'])).join(),
      'digitCount': children.fold<int>(0, (a, c) => a + inum(c['digitCount'])),
      'alphaCount': alphaSum,
      'alnumText': children.map((c) => sstr(c['alnumText'])).join(),
      'numericLike': children.every((c) => c['numericLike'] == true),
      'numericRatio':
          roundN(ratioWeighted / math.max(1, digitCountSum), 4),
      'lookalikeApplied': [
        for (final c in children) ...(c['lookalikeApplied'] as List? ?? const [])
      ],
      'unicodeChanged': children.any((c) => c['unicodeChanged'] == true),
      'confidence': roundN(confSum / math.max(1, weightSum), 4),
      'detectionConfidence': roundN(detSum / children.length, 4),
      'polygon': polygon,
      'boundingBox': {
        'x': roundN(x0, 2),
        'y': roundN(y0, 2),
        'width': roundN(x1 - x0, 2),
        'height': roundN(y1 - y0, 2),
      },
      'angleDeg': children.first['angleDeg'],
      'coordinateSpace': 'ORIGINAL_FRAME',
      'childIds': children.map((c) => c['id']).toList(),
      'groupingRationale': {
        'rule': 'same_visual_line_numeric_fragments',
        'readingOrder': 'left_to_right_in_reading_orientation',
        'verticalOverlap': roundN(
            verticalOverlapRatio(
                asDynMap(children[0]['boundingBox']), asDynMap(children[1]['boundingBox'])),
            3),
        'gaps': gaps,
        'members': children.length,
      },
      'evidence': {'color': colorEvidenceFromChildren(children)},
      'provenance': {
        'hypothesisRotation': rotation,
        'childIds': children.map((c) => c['id']).toList(),
        'mapping': 'ORIGINAL_FRAME',
      },
    };
    outCandidates.add(item);
    groupedIds.addAll(members);
    groupIndex++;
  }
  for (var i = 0; i < items.length; i++) {
    if (groupedIds.contains(i)) continue;
    outCandidates.add(items[i]);
  }
  _sortItems(outCandidates);
  return {
    'items': items,
    'candidates': outCandidates,
    'groupCount': groupIndex,
    'decisions': decisions.take(200).toList(),
    'groupedChildCount': groupedIds.length,
    'ungroupedNumericSingles': items
        .asMap()
        .entries
        .where((e) =>
            e.value['numericLike'] == true &&
            !groupedIds.contains(e.key) &&
            inum(e.value['digitCount']) < 3)
        .length,
    'numericCount': numericIndices.length,
  };
}

// ---------------------------------------------------------------------------
// Classification
// ---------------------------------------------------------------------------

List<RegExp> compileKeywords(Map<String, dynamic> cfg) {
  final serialCfg = asDynMap(asDynMap(cfg['classification'])['serial']);
  return [
    for (final p in (serialCfg['keywordPatterns'] as List))
      RegExp(p.toString(), caseSensitive: false)
  ];
}

String? keywordMatch(String text, List<RegExp> keywords) {
  for (final pattern in keywords) {
    if (pattern.hasMatch(text)) return pattern.pattern;
  }
  return null;
}

(String?, Map<String, dynamic>?) nearbyKeyword(Map<String, dynamic> cand,
    List<Map<String, dynamic>> candidates, List<RegExp> keywords, Map<String, dynamic> cfg) {
  final box = asDynMap(cand['boundingBox']);
  final factor = dnum(asDynMap(asDynMap(cfg['classification'])['serial'])['keywordNearbyHeightFactor']);
  for (final other in candidates) {
    if (other['id'] == cand['id']) continue;
    final pattern = keywordMatch('${other['text']} ${other['rawText']}', keywords);
    if (pattern == null) continue;
    final obox = asDynMap(other['boundingBox']);
    final vOverlap = verticalOverlapRatio(box, obox);
    final gapLeft = dnum(box['x']) - (dnum(obox['x']) + dnum(obox['width']));
    if (vOverlap >= 0.5 &&
        -0.5 * dnum(obox['width']) <= gapLeft &&
        gapLeft <= factor * math.max(dnum(box['height']), dnum(obox['height']))) {
      return (pattern, other);
    }
  }
  return (null, null);
}

Map<String, dynamic> serialKeywordContext(Map<String, dynamic> cand,
    List<Map<String, dynamic>> candidates, List<RegExp> keywords, Map<String, dynamic> cfg) {
  final own = keywordMatch('${cand['text']} ${cand['rawText']}', keywords);
  String? nearbyPattern;
  Map<String, dynamic>? nearbyBox;
  if (own == null) {
    final nr = nearbyKeyword(cand, candidates, keywords, cfg);
    nearbyPattern = nr.$1;
    nearbyBox = nr.$2;
  }
  var sameRowSerialRegion = false;
  if (own == null && nearbyPattern == null) {
    final factor =
        dnum(asDynMap(asDynMap(cfg['classification'])['reading'])['serialRowSearchHeightFactor']);
    final box = asDynMap(cand['boundingBox']);
    for (final other in candidates) {
      if (other['id'] == cand['id']) continue;
      if (keywordMatch('${other['text']} ${other['rawText']}', keywords) == null) continue;
      final obox = asDynMap(other['boundingBox']);
      if (verticalOverlapRatio(box, obox) < 0.5) continue;
      if (horizontalGap(box, obox) <=
          factor * math.max(dnum(box['height']), dnum(obox['height']))) {
        sameRowSerialRegion = true;
        break;
      }
    }
  }
  return {
    'sameBox': own,
    'nearby': nearbyPattern,
    'nearbyBoxId': nearbyBox?['id'],
    'sameRowSerialRegion': sameRowSerialRegion,
  };
}

String readingSubtype(Map color, Map<String, dynamic> cfg) {
  final r = asDynMap(asDynMap(cfg['classification'])['reading']);
  final red = dnum(color['redFraction']);
  final dark = dnum(color['darkFraction']);
  final redPresent = red >= dnum(r['redFractionThreshold']);
  final darkPresent = dark >= dnum(r['darkFractionThreshold']);
  if (redPresent && darkPresent) return 'combined';
  if (redPresent) return 'fractional';
  if (darkPresent) return 'integer';
  return 'unknown_band';
}

Map<String, dynamic>? bandPartner(
    Map<String, dynamic> cand, List<Map<String, dynamic>> candidates) {
  final box = asDynMap(cand['boundingBox']);
  final avgH = dnum(box['height']);
  for (final other in candidates) {
    if (other['id'] == cand['id'] || other['numericLike'] != true) continue;
    final obox = asDynMap(other['boundingBox']);
    if (verticalOverlapRatio(box, obox) < 0.5) continue;
    final gap = horizontalGap(box, obox);
    if (gap <= 1.5 * math.max(avgH, dnum(obox['height']))) return other;
  }
  return null;
}

Map<String, dynamic> scoreMeterReading(Map<String, dynamic> cand,
    List<Map<String, dynamic>> candidates, List<int> imageSize, Map<String, dynamic> cfg,
    [List<RegExp>? keywords]) {
  final r = asDynMap(asDynMap(cfg['classification'])['reading']);
  final box = asDynMap(cand['boundingBox']);
  final color = asDynMap(asDynMap(cand['evidence'])['color']);
  final score = _ScoreAcc();
  final context =
      keywords != null ? serialKeywordContext(cand, candidates, keywords, cfg) : null;
  score.addScore(
      'numericRatio',
      0.25 *
          math.min(1.0,
              dnum(cand['numericRatio']) / math.max(1e-6, dnum(r['numericRatioFullScore']))),
      'numeric_character_ratio');
  final digits = inum(cand['digitCount']);
  if (digits >= inum(r['idealDigitMin']) && digits <= inum(r['idealDigitMax'])) {
    score.addScore('digitCount', 0.20, 'digit_count_in_typical_band_range');
  } else if (digits >= 2 && digits <= 3) {
    score.addScore('digitCount', 0.05, 'short_digit_group');
  } else if (digits >= 11 && digits <= 14) {
    score.addScore('digitCount', 0.0, 'long_digit_group');
  } else if (digits == 1) {
    score.addScore('digitCount', -dnum(r['singleDigitPenalty']), 'single_digit_token_penalty');
  } else if (digits > 14) {
    score.addScore('digitCount', -0.10, 'too_many_digits_for_one_band');
  } else {
    score.addScore('digitCount', 0.0, 'no_digits');
  }
  score.addScore('recognitionConfidence', dnum(r['confWeight']) * dnum(cand['confidence']),
      'ocr_recognition_confidence');
  final aspect = dnum(box['width']) / math.max(1e-6, dnum(box['height']));
  if (aspect >= 2.5) {
    score.addScore('geometryAspect', 0.12, 'wide_band_aspect');
  } else if (aspect >= 1.2) {
    score.addScore('geometryAspect', 0.06, 'moderate_band_aspect');
  }
  final relH = dnum(box['height']) / math.max(1.0, imageSize[1].toDouble());
  if (relH >= 0.012 && relH <= 0.12) {
    score.addScore('geometryRelativeHeight', 0.06, 'plausible_band_text_height');
  }
  if (dnum(color['darkFraction']) >= dnum(r['darkFractionThreshold'])) {
    score.addScore('colorDarkBand', 0.15, 'dark_integer_band_color');
  }
  if (dnum(color['redFraction']) >= dnum(r['redFractionThreshold'])) {
    score.addScore('colorRedBand', 0.15, 'red_decimal_band_color');
  }
  if (bandPartner(cand, candidates) != null) {
    score.addScore('bandPartner', dnum(r['bandPartnerBonus']), 'adjacent_numeric_band_partner');
  }
  if (inum(cand['alphaCount']) >= 1) {
    score.addScore('alphaLetters', -dnum(r['labelPenalty']), 'contains_ascii_letters_likely_label');
  }
  final subtype = readingSubtype(color, cfg);
  if (subtype == 'unknown_band') {
    score.addScore(
        'colourBand', -dnum(r['unknownBandPenalty']), 'no_dark_or_red_band_colour_evidence');
  }
  if (context != null) {
    if (context['sameBox'] != null || context['nearby'] != null) {
      score.addScore(
          'serialLabelContext', -dnum(r['serialContextPenalty']), 'serial_label_context_penalty');
    } else if (context['sameRowSerialRegion'] == true) {
      score.addScore('serialRowRegion', -dnum(r['serialRowPenalty']),
          'same_row_as_serial_label_penalty');
    }
  }
  final result = score.asDict();
  result['subtype'] = subtype;
  result['serialContext'] = context;
  result['calibration'] = 'heuristic, not calibrated';
  return result;
}

final RegExp _labelSplitRe = RegExp(
  r'^(.*?(?:serial(?:\s*(?:no|number|#))?|s\.?\s*/?\s*n\.?|no\.?|model|شماره|سریال|سری)[\s.:#\-]*)(.+)$',
  caseSensitive: false,
);

String? _serialValue(String text, String rawText) {
  for (final source in [text, rawText]) {
    final match = _labelSplitRe.firstMatch(source.trim());
    if (match != null) {
      final rest = match.group(2) ?? '';
      final cleaned = StringBuffer();
      for (final r in rest.runes) {
        final ch = String.fromCharCode(r);
        if (_isAsciiAlnum(r) || ch == '-' || ch == '/' || r > 0x7F && !_isSpaceRune(r)) {
          cleaned.write(ch);
        }
      }
      final c = cleaned.toString();
      final digitCount = c.runes.where(_isAsciiDigit).length;
      if (digitCount >= 3) return c;
    }
  }
  final compact = StringBuffer();
  for (final r in text.runes) {
    final ch = String.fromCharCode(r);
    if (_isAsciiAlnum(r) || ch == '-' || ch == '/') compact.write(ch);
  }
  final out = compact.toString();
  return out.isEmpty ? null : out;
}

Map<String, dynamic> scoreSerialNumber(Map<String, dynamic> cand,
    List<Map<String, dynamic>> candidates, List<RegExp> keywords, List<int> imageSize,
    Map<String, dynamic> cfg) {
  final s = asDynMap(asDynMap(cfg['classification'])['serial']);
  final box = asDynMap(cand['boundingBox']);
  final compact = sstr(cand['text']);
  final alnum = sstr(cand['alnumText']);
  final digits = inum(cand['digitCount']);
  final length = runeLen(compact);
  final score = _ScoreAcc();
  var eligible = true;
  final alnumRatio = runeLen(alnum) / math.max(1, length);
  if (runeLen(alnum) < 4 || digits < inum(s['minDigits']) || alnumRatio < dnum(s['minAlnumRatio'])) {
    eligible = false;
    score.rejected.add('composition_not_serial_like');
  }
  if (!eligible) {
    final result = score.asDict();
    result.addAll({
      'eligible': false,
      'valueCandidate': null,
      'calibration': 'heuristic, not calibrated',
    });
    return result;
  }
  final ownKeyword = keywordMatch('$compact ${cand['rawText']}', keywords);
  String? nearbyPattern;
  Map<String, dynamic>? nearbyBox;
  if (ownKeyword == null) {
    final nr = nearbyKeyword(cand, candidates, keywords, cfg);
    nearbyPattern = nr.$1;
    nearbyBox = nr.$2;
  }
  if (ownKeyword != null) {
    score.addScore('keywordSameBox', dnum(s['keywordSameBoxBonus']),
        'serial_keyword_in_box:$ownKeyword');
  } else if (nearbyPattern != null) {
    score.addScore('keywordNearby', dnum(s['keywordNearbyBonus']),
        'serial_keyword_nearby:$nearbyPattern');
  }
  if (length >= inum(s['idealLengthMin']) && length <= inum(s['idealLengthMax'])) {
    score.addScore('length', 0.20, 'plausible_serial_length');
  } else if (length < inum(s['idealLengthMin'])) {
    score.addScore('length', 0.05, 'short_token');
  } else if (length <= 26) {
    score.addScore('length', 0.0, 'longer_than_typical');
  } else {
    score.addScore('length', -0.15, 'too_long_token');
  }
  final mixed = digits >= 2 && (runeLen(alnum) - digits) >= 1;
  if (mixed) score.addScore('mixedAlphanumeric', 0.12, 'mixed_alphanumeric');
  if (digits / math.max(1, length) >= 0.5) {
    score.addScore('digitMajority', 0.08, 'digit_majority');
  }
  score.addScore('recognitionConfidence', 0.18 * dnum(cand['confidence']),
      'ocr_recognition_confidence');
  final relH = dnum(box['height']) / math.max(1.0, imageSize[1].toDouble());
  if (relH >= dnum(s['minHeightFraction']) && relH <= dnum(s['maxHeightFraction'])) {
    score.addScore('geometryRelativeHeight', 0.08, 'plausible_text_height');
  }
  final aspect = dnum(box['width']) / math.max(1e-6, dnum(box['height']));
  if (aspect >= 1.5 && aspect <= 12.0) {
    score.addScore('geometryAspect', 0.05, 'plausible_text_box_aspect');
  }
  if (ownKeyword == null && nearbyPattern == null) {
    if (RegExp(r'[A-Za-z\u0600-\u06FF]{2,}').hasMatch(compact)) {
      score.addScore('wordLikeLetters', -dnum(s['wordLikeLetterPenalty']),
          'contains_word_like_letters_label_like');
    }
    score.addScore(
        'noContext', -dnum(s['noContextPenalty']), 'no_serial_keyword_context_penalty');
  }
  if (length > 26) {
    score.addScore('veryLongLine', -0.15, 'very_long_line_penalty');
  }
  final result = score.asDict();
  result.addAll({
    'eligible': true,
    'valueCandidate': _serialValue(compact, sstr(cand['rawText'])),
    'labelEvidence': {
      'sameBox': ownKeyword,
      'nearby': nearbyPattern,
      'nearbyBoxId': nearbyBox?['id'],
    },
    'calibration': 'heuristic, not calibrated',
  });
  return result;
}

List<Map<String, dynamic>> classifyCandidates(List<Map<String, dynamic>> candidates,
    List<int> imageSize, int rotation, Map<String, dynamic> cfg) {
  final keywords = compileKeywords(cfg);
  final out = <Map<String, dynamic>>[];
  for (final cand in candidates) {
    final item = Map<String, dynamic>.from(cand);
    final reading = scoreMeterReading(cand, candidates, imageSize, cfg, keywords);
    final serial = scoreSerialNumber(cand, candidates, keywords, imageSize, cfg);
    final uncertainty = <String>[];
    if (cand['numericLike'] != true) uncertainty.add('not_numeric_like');
    if (cand['kind'] == 'group') uncertainty.add('grouped_from_fragments');
    if ((cand['lookalikeApplied'] as List?)?.isNotEmpty == true) {
      uncertainty.add('contextual_lookalike_folding_applied');
    }
    item['classification'] = {
      'meterReading': reading,
      'serialNumber': serial,
      'uncertaintyReasons': uncertainty,
      'hypothesisRotation': rotation,
      'calibration': 'heuristic, not calibrated',
    };
    out.add(item);
  }
  return out;
}

// ---------------------------------------------------------------------------
// v1 resolver (used for orientation fallback and v3 serial fallback)
// ---------------------------------------------------------------------------

const String kDetected = 'DETECTED';
const String kUncertain = 'UNCERTAIN';
const String kNotFound = 'NOT_FOUND';

double _overlapRatio(Map a, Map b) {
  final overlap = math.max(
      0.0,
      math.min(dnum(a['y']) + dnum(a['height']), dnum(b['y']) + dnum(b['height'])) -
          math.max(dnum(a['y']), dnum(b['y'])));
  return overlap / math.max(1e-6, math.min(dnum(a['height']), dnum(b['height'])));
}

({bool ok, List<String> reasons}) _readingSideOk(
    Map<String, dynamic> intBox, Map<String, dynamic> fracBox, int rotation, Map<String, dynamic> cfg) {
  final r = asDynMap(cfg['resolver']);
  final reasons = <String>[];
  if (_overlapRatio(intBox, fracBox) < dnum(r['bandMinVerticalOverlap'])) {
    reasons.add('fractional_band_vertical_misalignment');
  }
  final gap = horizontalGap(intBox, fracBox);
  final avgH = (dnum(intBox['height']) + dnum(fracBox['height'])) / 2.0;
  if (gap > dnum(r['bandMaxGapHeightFactor']) * avgH) {
    reasons.add('fractional_band_too_far');
  }
  if (rotation == 0 && dnum(fracBox['x']) <= dnum(intBox['x'])) {
    reasons.add('fractional_band_not_after_integer_in_reading_order');
  }
  if (rotation == 180 && dnum(fracBox['x']) >= dnum(intBox['x'])) {
    reasons.add('fractional_band_not_after_integer_in_reading_order');
  }
  return (ok: reasons.isEmpty, reasons: reasons);
}

Map<String, dynamic> splitCombinedCandidateV1(Map<String, dynamic> cand, int rotation) {
  final text = sstr(cand['normalizedText']);
  final color = asDynMap(asDynMap(cand['evidence'])['color']);
  if (text.contains('.')) {
    final idx = text.indexOf('.');
    final integerText =
        text.substring(0, idx).runes.where(_isAsciiDigit).map(String.fromCharCode).join();
    final fractionalText =
        text.substring(idx + 1).runes.where(_isAsciiDigit).map(String.fromCharCode).join();
    if (integerText.isNotEmpty && fractionalText.isNotEmpty) {
      return {
        'ok': true,
        'integerText': integerText,
        'fractionalText': fractionalText,
        'method': 'explicit_decimal_separator_in_token',
        'uncertain': false,
      };
    }
  }
  final digits = sstr(cand['digits']);
  final n = digits.length;
  final redColFraction = dnum(color['redColumnFraction']);
  if (n < 2 || redColFraction <= 0.02 || redColFraction >= 0.98) {
    return {
      'ok': false,
      'reason': 'no_usable_red_boundary_or_separator',
      'uncertain': true,
    };
  }
  final fracCount = (n * redColFraction).round();
  if (fracCount < 1 || fracCount >= n) {
    return {
      'ok': false,
      'reason': 'color_boundary_split_out_of_range',
      'uncertain': true,
    };
  }
  final redOnLeft = color['redOnLeft'] == true;
  final redAtReadingStart = (redOnLeft && rotation == 0) || ((!redOnLeft) && rotation == 180);
  final String integerText, fractionalText;
  if (redAtReadingStart) {
    fractionalText = digits.substring(0, fracCount);
    integerText = digits.substring(fracCount);
  } else {
    fractionalText = digits.substring(n - fracCount);
    integerText = digits.substring(0, n - fracCount);
  }
  if (integerText.isEmpty || fractionalText.isEmpty) {
    return {
      'ok': false,
      'reason': 'empty_part_after_split',
      'uncertain': true,
    };
  }
  return {
    'ok': true,
    'integerText': integerText,
    'fractionalText': fractionalText,
    'method': 'color_boundary_proportional_split',
    'uncertain': true,
  };
}

Map<String, dynamic> resolveReadingV1(List<Map<String, dynamic>> classified,
    List<int> imageSize, int rotation, Map<String, dynamic> cfg) {
  final r = asDynMap(cfg['resolver']);
  final options = <Map<String, dynamic>>[];
  final integers = <Map<String, dynamic>>[];
  final fractionals = <Map<String, dynamic>>[];
  final combineds = <Map<String, dynamic>>[];
  for (final c in classified) {
    if (c['numericLike'] != true) continue;
    final mr = asDynMap(asDynMap(c['classification'])['meterReading']);
    final subtype = mr['subtype'];
    final score = dnum(mr['score']);
    if ((subtype == 'integer' || subtype == 'unknown_band') &&
        inum(c['digitCount']) >= 2 &&
        score >= dnum(r['readingUncertainScore']) * 0.8) {
      integers.add(c);
    } else if (subtype == 'fractional' &&
        inum(c['digitCount']) >= 1 &&
        score >= dnum(r['readingUncertainScore']) * 0.6) {
      fractionals.add(c);
    } else if (subtype == 'combined' && score >= dnum(r['readingUncertainScore'])) {
      combineds.add(c);
    }
  }
  for (final cand in integers) {
    final score = dnum(asDynMap(asDynMap(cand['classification'])['meterReading'])['score']);
    Map<String, dynamic>? bestFrac;
    final fracRejections = <String, List<String>>{};
    final sortedFracs = [...fractionals]
      ..sort((a, b) => dnum(asDynMap(asDynMap(b['classification'])['meterReading'])['score'])
          .compareTo(dnum(asDynMap(asDynMap(a['classification'])['meterReading'])['score'])));
    for (final frac in sortedFracs) {
      final okr = _readingSideOk(
          asDynMap(cand['boundingBox']), asDynMap(frac['boundingBox']), rotation, cfg);
      if (okr.ok) {
        bestFrac = frac;
        break;
      }
      fracRejections[sstr(frac['id'])] = okr.reasons;
    }
    Map<String, dynamic> option;
    if (bestFrac != null) {
      final fracScore =
          dnum(asDynMap(asDynMap(bestFrac['classification'])['meterReading'])['score']);
      final optionScore = 0.75 * score + 0.25 * fracScore;
      option = {
        'optionType': 'integer_plus_fractional',
        'integerText': cand['digits'],
        'fractionalText': bestFrac['digits'],
        'score': roundN(optionScore, 4),
        'box': unionBox(
            asDynMap(cand['boundingBox']), asDynMap(bestFrac['boundingBox'])),
        'candidateIds': [cand['id'], bestFrac['id']],
        'uncertaintyReasons': <String>[],
      };
    } else {
      option = {
        'optionType': 'integer_only',
        'integerText': cand['digits'],
        'fractionalText': null,
        'score': roundN(score, 4),
        'box': asDynMap(cand['boundingBox']),
        'candidateIds': [cand['id']],
        'uncertaintyReasons': fractionals.isNotEmpty ? ['no_fractional_candidate'] : <String>[],
      };
    }
    if (fracRejections.isNotEmpty) option['rejectedFractionalPairs'] = fracRejections;
    options.add(option);
  }
  for (final cand in combineds) {
    final split = splitCombinedCandidateV1(cand, rotation);
    if (split['ok'] != true) continue;
    final score = 0.95 * dnum(asDynMap(asDynMap(cand['classification'])['meterReading'])['score']);
    options.add({
      'optionType': 'combined_token_split',
      'integerText': split['integerText'],
      'fractionalText': split['fractionalText'],
      'score': roundN(score, 4),
      'box': asDynMap(cand['boundingBox']),
      'candidateIds': [cand['id']],
      'uncertaintyReasons':
          split['uncertain'] == true ? ['combined_token_split_heuristic'] : <String>[],
      'splitMethod': split['method'],
    });
  }
  options.sort((a, b) {
    final c = dnum(b['score']).compareTo(dnum(a['score']));
    if (c != 0) return c;
    return sstr((a['candidateIds'] as List).first)
        .compareTo(sstr((b['candidateIds'] as List).first));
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
    'alternatives': [
      for (final o in options.take(5))
        {
          'optionType': o['optionType'],
          'score': o['score'],
          'integerText': o['integerText'],
          'fractionalText': o['fractionalText'],
          'candidateIds': o['candidateIds'],
        }
    ],
    'selectedOption': null,
  };
  if (options.isEmpty) {
    result['reasons'] = ['NO_READING_CANDIDATES'];
    return result;
  }
  final top = options.first;
  Map<String, dynamic>? runner;
  for (final o in options.skip(1)) {
    if (iouBox(asDynMap(o['box']), asDynMap(top['box'])) < 0.5) {
      runner = o;
      break;
    }
  }
  final ambiguous = runner != null &&
      (dnum(top['score']) - dnum(runner['score'])) < dnum(r['readingAmbiguityGap']);
  final confidence = dnum(top['score']) * (ambiguous ? 0.6 : 1.0);
  result['confidence'] = roundN(clip01(confidence), 4);
  result['selectedOption'] = top;
  result['boundingBox'] = boxToList(asDynMap(top['box']));
  if (ambiguous) {
    result['status'] = kUncertain;
    result['reasons'] = ['AMBIGUOUS_READING_CANDIDATES'];
    return result;
  }
  if (dnum(top['score']) < dnum(r['readingUncertainScore'])) {
    result['status'] = kNotFound;
    result['reasons'] = ['READING_CANDIDATES_BELOW_UNCERTAIN_THRESHOLD'];
    result['boundingBox'] = null;
    return result;
  }
  if (dnum(top['score']) < dnum(r['readingDetectedScore'])) {
    result['status'] = kUncertain;
    result['reasons'] = ['READING_SCORE_BELOW_DETECTED_THRESHOLD'];
    return result;
  }
  result['status'] = kDetected;
  result['integerPart'] = top['integerText'];
  result['fractionalPart'] = top['fractionalText'];
  result['value'] = '${top['integerText']}${top['fractionalText'] != null ? '.${top['fractionalText']}' : ''}';
  result['reasons'] = ['RANKED_TOP_CANDIDATE_WITH_CLEAR_MARGIN'];
  return result;
}

Map<String, dynamic> resolveSerialV1(List<Map<String, dynamic>> classified,
    Map<String, dynamic> reading, List<int> imageSize, int rotation, Map<String, dynamic> cfg) {
  final r = asDynMap(cfg['resolver']);
  final readingBox = boxFromList(reading['boundingBox']);
  final scored = <Map<String, dynamic>>[];
  final rejected = <Map<String, dynamic>>[];
  for (final cand in classified) {
    final serial = asDynMap(asDynMap(cand['classification'])['serialNumber']);
    if (serial['eligible'] != true) continue;
    final score = dnum(serial['score']);
    if (score < dnum(r['serialUncertainScore'])) continue;
    final label = asDynMap(serial['labelEvidence']);
    final hasKeyword = label['sameBox'] != null || label['nearby'] != null;
    if (readingBox != null &&
        iouBox(asDynMap(cand['boundingBox']), readingBox) > 0.5 &&
        !hasKeyword) {
      rejected.add({'candidateId': cand['id'], 'reason': 'overlaps_selected_meter_reading'});
      continue;
    }
    scored.add({
      'candidateId': cand['id'],
      'text': serial['valueCandidate'],
      'rawText': cand['rawText'],
      'score': score,
      'box': cand['boundingBox'],
      'reasons': serial['matchedRules'],
      'rejectedRules': serial['rejectedRules'],
      'confidence': cand['confidence'],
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
        {'candidateId': s['candidateId'], 'score': s['score'], 'value': s['text']}
    ],
    'rejectedCandidates': rejected,
    'selectedCandidateId': null,
  };
  if (scored.isEmpty) {
    result['reasons'] = ['NO_SERIAL_CANDIDATES'];
    return result;
  }
  final top = scored.first;
  Map<String, dynamic>? runner;
  for (final s in scored.skip(1)) {
    if (iouBox(asDynMap(s['box']), asDynMap(top['box'])) < 0.5) {
      runner = s;
      break;
    }
  }
  final ambiguous = runner != null &&
      (dnum(top['score']) - dnum(runner['score'])) < dnum(r['serialAmbiguityGap']);
  final confidence = dnum(top['score']) * (ambiguous ? 0.6 : 1.0);
  result['confidence'] = roundN(clip01(confidence), 4);
  result['boundingBox'] = boxToList(asDynMap(top['box']));
  result['selectedCandidateId'] = top['candidateId'];
  if (ambiguous) {
    result['status'] = kUncertain;
    result['reasons'] = ['AMBIGUOUS_SERIAL_CANDIDATES'];
    return result;
  }
  if (dnum(top['score']) < dnum(r['serialDetectedScore'])) {
    result['status'] = kUncertain;
    result['reasons'] = ['SERIAL_SCORE_BELOW_DETECTED_THRESHOLD'];
    return result;
  }
  if (sstr(top['text']).isEmpty) {
    result['status'] = kUncertain;
    result['reasons'] = ['SERIAL_VALUE_NOT_READABLE'];
    return result;
  }
  result['status'] = kDetected;
  result['value'] = top['text'];
  result['reasons'] = ['RANKED_TOP_SERIAL_CANDIDATE_WITH_CLEAR_MARGIN'];
  return result;
}
