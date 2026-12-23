// Gas Meter OCR E2E — standalone Flutter test app.
//
// Captures or picks a meter photo, runs the local pure-Dart OCR-first Phase-3
// pipeline (PP-OCRv6_small via ONNX Runtime) on the device, and shows the meter
// reading and serial number in ORIGINAL_FRAME coordinates.
//
// No network calls, no backend, no ground-truth access at runtime.

import 'dart:async';
import 'dart:io';
import 'dart:typed_data';

import 'package:flutter/foundation.dart' show kIsWeb;
import 'package:flutter/material.dart';
import 'package:image_picker/image_picker.dart';

import 'ocr/image_utils.dart';
import 'ocr/pipeline.dart';
import 'ocr/ppocr.dart';
import 'ocr_first_adapter.dart';

Future<void> main() async {
  WidgetsFlutterBinding.ensureInitialized();
  runApp(const GasMeterOcrApp());
}

typedef PipelineRunner = Future<PipelineResult> Function(Uint8List bytes, String? sourceName);
typedef ImagePickerFn = Future<Uint8List?> Function(ImageSource source);

/// Lazily loads the bundled ONNX models once and reuses the OCR engine.
class LocalOcrEngine {
  LocalOcrEngine._();

  static final LocalOcrEngine instance = LocalOcrEngine._();

  PpOcrEngine? _engine;
  OcrFirstPipelineV3? _pipeline;
  Future<OcrFirstPipelineV3>? _pipelineFuture;

  Future<OcrFirstPipelineV3> _ensurePipeline() {
    final existing = _pipeline;
    if (existing != null) return Future.value(existing);
    return _pipelineFuture ??= _load();
  }

  Future<OcrFirstPipelineV3> _load() async {
    final engine = await PpOcrEngine.load();
    _engine = engine;
    final pipeline = OcrFirstPipelineV3(
      fullOcr: (BgrImage img) async {
        final tokens = await engine.detectAndRecognize(img);
        return [
          for (final t in tokens)
            FullOcrBox(
              polygon: [
                [t.box.x0, t.box.y0],
                [t.box.x1, t.box.y0],
                [t.box.x1, t.box.y1],
                [t.box.x0, t.box.y1],
              ],
              text: t.text,
              recConfidence: t.confidence,
              detConfidence: t.detConfidence,
            )
        ];
      },
      cropRecognizer: (crop) => engine.recognizeCrop(crop),
    );
    // Warm up the ONNX sessions so the first analysis is responsive.
    try {
      await engine.warmup();
    } catch (_) {
      // Warmup is best-effort only.
    }
    _pipeline = pipeline;
    return pipeline;
  }

  Future<PipelineResult> analyze(Uint8List bytes, String? sourceName) async {
    final pipeline = await _ensurePipeline();
    return pipeline.processBytes(bytes, sourceName: sourceName);
  }

  Future<void> close() async {
    await _engine?.close();
    _engine = null;
    _pipeline = null;
    _pipelineFuture = null;
  }
}

class GasMeterOcrApp extends StatelessWidget {
  const GasMeterOcrApp({
    super.key,
    this.runner,
    this.imagePicker,
    this.initialImagePath,
  });

  /// Test seams. Production uses the on-device ONNX pipeline and image_picker.
  final PipelineRunner? runner;
  final ImagePickerFn? imagePicker;
  final String? initialImagePath;

  @override
  Widget build(BuildContext context) {
    final colorScheme = ColorScheme.fromSeed(
      seedColor: const Color(0xFF00A884),
      brightness: Brightness.dark,
    );
    return MaterialApp(
      title: 'Gas Meter OCR E2E',
      debugShowCheckedModeBanner: false,
      theme: ThemeData(
        colorScheme: colorScheme,
        useMaterial3: true,
        scaffoldBackgroundColor: const Color(0xFF0E1513),
        cardTheme: CardThemeData(
          elevation: 0,
          color: const Color(0xFF17211F),
          shape: RoundedRectangleBorder(borderRadius: BorderRadius.circular(16)),
        ),
      ),
      home: OcrHomePage(
        runner: runner,
        imagePicker: imagePicker,
        initialImagePath: initialImagePath,
      ),
    );
  }
}

class OcrHomePage extends StatefulWidget {
  const OcrHomePage({
    super.key,
    this.runner,
    this.imagePicker,
    this.initialImagePath,
  });

  final PipelineRunner? runner;
  final ImagePickerFn? imagePicker;
  final String? initialImagePath;

  @override
  State<OcrHomePage> createState() => _OcrHomePageState();
}

class _OcrHomePageState extends State<OcrHomePage> {
  Uint8List? _imageBytes;
  String? _imageName;
  bool _busy = false;
  String _progressLabel = '';
  String? _error;
  PipelineResult? _result;
  OcrFirstResponse? _public;
  final ImagePicker _picker = ImagePicker();

  @override
  void initState() {
    super.initState();
    final initial = widget.initialImagePath ?? _environmentInitialImage();
    if (initial != null && initial.isNotEmpty) {
      // Defer until first frame so setState is safe and the loading UI paints.
      WidgetsBinding.instance.addPostFrameCallback((_) {
        _loadImageFile(initial);
      });
    }
  }

  String? _environmentInitialImage() {
    if (kIsWeb) return null;
    try {
      final v = Platform.environment['E2E_TEST_IMAGE'];
      return (v != null && v.isNotEmpty) ? v : null;
    } catch (_) {
      return null;
    }
  }

  Future<void> _loadImageFile(String path) async {
    try {
      final file = File(path);
      final bytes = await file.readAsBytes();
      await _analyze(bytes, file.uri.pathSegments.isEmpty ? path : file.uri.pathSegments.last);
    } catch (e) {
      if (!mounted) return;
      setState(() {
        _busy = false;
        _error = 'Could not read image file: $e';
      });
    }
  }

  Future<void> _pickAndAnalyze(ImageSource source) async {
    if (_busy) return;
    setState(() {
      _error = null;
    });
    try {
      Uint8List? bytes;
      String? name;
      final customPicker = widget.imagePicker;
      if (customPicker != null) {
        bytes = await customPicker(source);
      } else {
        final XFile? file = await _picker.pickImage(
          source: source,
          preferredCameraDevice: CameraDevice.rear,
        );
        if (file != null) {
          bytes = await file.readAsBytes();
          name = file.name;
        }
      }
      if (bytes == null) return; // user cancelled
      await _analyze(bytes, name ?? (source == ImageSource.camera ? 'camera_capture.jpg' : 'gallery_image.jpg'));
    } catch (e) {
      if (!mounted) return;
      setState(() {
        _busy = false;
        _error = source == ImageSource.camera
            ? 'Camera capture failed: $e'
            : 'Image selection failed: $e';
      });
    }
  }

  Future<void> _analyze(Uint8List bytes, String? name) async {
    if (!mounted) return;
    setState(() {
      _imageBytes = bytes;
      _imageName = name;
      _result = null;
      _public = null;
      _error = null;
      _busy = true;
      _progressLabel = 'Preparing on-device OCR engine…';
    });
    // Let the loading state paint before the CPU-heavy decode/OCR work starts.
    await Future<void>.delayed(const Duration(milliseconds: 16));
    if (!mounted) return;
    setState(() {
      _progressLabel = 'Analyzing image on device…';
    });
    try {
      final runner = widget.runner ??
          (Uint8List b, String? n) => LocalOcrEngine.instance.analyze(b, n);
      final result = await runner(bytes, name);
      final parsed = OcrFirstResponse.parse(result.publicJson);
      if (!mounted) return;
      setState(() {
        _result = result;
        _public = parsed;
        _busy = false;
        _error = null;
      });
      _e2eLog(
          'UI_OCR_RESULT name=${name ?? ''} status=${parsed.status} '
          'rot=${parsed.orientation.rotation} '
          'reading=${parsed.meterReading.status}:${parsed.meterReading.value ?? ''} '
          'serial=${parsed.serialNumber.status}:${parsed.serialNumber.value ?? ''} '
          'quality=${parsed.quality.status} '
          'ms=${result.timingsMs['total_ms'] ?? ''}');
    } catch (e) {
      _e2eLog('UI_OCR_ERROR name=${name ?? ''} error=$e');
      if (!mounted) return;
      setState(() {
        _busy = false;
        _error = 'OCR failed: $e';
      });
    }
  }

  /// Optional single-line stdout markers used by the headless Linux E2E check
  /// (only when E2E_TEST_IMAGE or E2E_LOG is set; never enabled in normal use).
  void _e2eLog(String line) {
    if (kIsWeb) return;
    final enabled = (Platform.environment['E2E_TEST_IMAGE']?.isNotEmpty ?? false) ||
        (Platform.environment['E2E_LOG']?.isNotEmpty ?? false);
    if (enabled) stdout.writeln(line);
  }

  @override
  Widget build(BuildContext context) {
    final theme = Theme.of(context);
    final canRun = !_busy;
    return Scaffold(
      appBar: AppBar(
        title: const Text('Gas Meter OCR — E2E'),
        backgroundColor: Colors.transparent,
        actions: [
          if (_imageBytes != null && !_busy)
            IconButton(
              key: const Key('retry-analysis'),
              tooltip: 'Run OCR again',
              icon: const Icon(Icons.refresh),
              onPressed: () => _analyze(_imageBytes!, _imageName),
            ),
        ],
      ),
      body: SafeArea(
        child: ListView(
          padding: const EdgeInsets.fromLTRB(16, 8, 16, 32),
          children: [
            _buildActionBar(canRun),
            const SizedBox(height: 12),
            if (_error != null) ...[
              _ErrorBanner(message: _error!),
              const SizedBox(height: 12),
            ],
            if (_imageBytes != null) _buildPreviewCard(theme),
            if (_busy) ...[
              const SizedBox(height: 12),
              _LoadingCard(label: _progressLabel),
            ],
            if (_public != null && _result != null) ...[
              const SizedBox(height: 12),
              _ResultSection(result: _result!, response: _public!),
            ],
            if (_imageBytes == null && !_busy) ...[
              const SizedBox(height: 24),
              _EmptyState(),
            ],
          ],
        ),
      ),
    );
  }

  Widget _buildActionBar(bool enabled) {
    return Wrap(
      spacing: 12,
      runSpacing: 8,
      children: [
        FilledButton.icon(
          key: const Key('pick-camera'),
          onPressed: enabled ? () => _pickAndAnalyze(ImageSource.camera) : null,
          icon: const Icon(Icons.photo_camera_outlined),
          label: const Text('Take photo'),
        ),
        FilledButton.tonalIcon(
          key: const Key('pick-gallery'),
          onPressed: enabled ? () => _pickAndAnalyze(ImageSource.gallery) : null,
          icon: const Icon(Icons.photo_library_outlined),
          label: const Text('Choose from gallery'),
        ),
      ],
    );
  }

  Widget _buildPreviewCard(ThemeData theme) {
    final imgW = _result?.sourceWidth ?? 0;
    final imgH = _result?.sourceHeight ?? 0;
    final showOverlay = _public != null && imgW > 0 && imgH > 0;
    return Card(
      clipBehavior: Clip.antiAlias,
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.stretch,
        children: [
          if (showOverlay)
            ConstrainedBox(
              constraints: const BoxConstraints(maxHeight: 430),
              child: Center(
                child: AspectRatio(
                  aspectRatio: imgW / imgH,
                  child: Stack(
                    fit: StackFit.expand,
                    children: [
                      Image.memory(
                        _imageBytes!,
                        fit: BoxFit.fill,
                        gaplessPlayback: true,
                        errorBuilder: (context, err, stack) =>
                            const Center(child: Icon(Icons.broken_image_outlined, size: 48)),
                      ),
                      RepaintBoundary(
                        child: CustomPaint(
                          key: const Key('preview-overlay'),
                          painter: OcrBoxOverlayPainter(
                            readingBox: _public!.meterReading.boundingBox,
                            serialBox: _public!.serialNumber.boundingBox,
                            imageWidth: imgW.toDouble(),
                            imageHeight: imgH.toDouble(),
                          ),
                        ),
                      ),
                    ],
                  ),
                ),
              ),
            )
          else
            ConstrainedBox(
              constraints: const BoxConstraints(maxHeight: 360, minHeight: 140),
              child: Image.memory(
                _imageBytes!,
                fit: BoxFit.contain,
                gaplessPlayback: true,
                errorBuilder: (context, err, stack) => const Center(
                  child: Padding(
                    padding: EdgeInsets.all(24),
                    child: Column(
                      mainAxisSize: MainAxisSize.min,
                      children: [
                        Icon(Icons.broken_image_outlined, size: 48),
                        SizedBox(height: 8),
                        Text('Preview is not available for this image'),
                      ],
                    ),
                  ),
                ),
              ),
            ),
          if (_imageName != null)
            Padding(
              padding: const EdgeInsets.symmetric(horizontal: 12, vertical: 8),
              child: Row(
                children: [
                  const Icon(Icons.image_outlined, size: 16),
                  const SizedBox(width: 6),
                  Expanded(
                    child: Text(
                      _imageName!,
                      overflow: TextOverflow.ellipsis,
                      style: theme.textTheme.bodySmall,
                    ),
                  ),
                  if (showOverlay) ...[
                    _LegendDot(color: readingBoxColor, label: 'Meter reading'),
                    const SizedBox(width: 10),
                    _LegendDot(color: serialBoxColor, label: 'Serial number'),
                  ],
                ],
              ),
            ),
        ],
      ),
    );
  }
}

const Color readingBoxColor = Color(0xFF4ADE80);
const Color serialBoxColor = Color(0xFF60A5FA);

class _LegendDot extends StatelessWidget {
  const _LegendDot({required this.color, required this.label});
  final Color color;
  final String label;

  @override
  Widget build(BuildContext context) {
    return Row(
      mainAxisSize: MainAxisSize.min,
      children: [
        Container(
          width: 10,
          height: 10,
          decoration: BoxDecoration(
            border: Border.all(color: color, width: 2),
            borderRadius: BorderRadius.circular(2),
          ),
        ),
        const SizedBox(width: 4),
        Text(label, style: Theme.of(context).textTheme.labelSmall),
      ],
    );
  }
}

class _EmptyState extends StatelessWidget {
  @override
  Widget build(BuildContext context) {
    final theme = Theme.of(context);
    return Card(
      child: Padding(
        padding: const EdgeInsets.all(24),
        child: Column(
          children: [
            Icon(Icons.document_scanner_outlined, size: 56, color: theme.colorScheme.primary),
            const SizedBox(height: 12),
            Text('Scan a gas meter', style: theme.textTheme.titleLarge),
            const SizedBox(height: 8),
            Text(
              'Take a photo or choose an image from the gallery. '
              'OCR runs entirely on this device and extracts the meter reading and serial number.',
              textAlign: TextAlign.center,
              style: theme.textTheme.bodyMedium,
            ),
            const SizedBox(height: 12),
            Text(
              'Supported layout: standard 5 integer + 3 decimal counter bands, 0° or 180° orientation.',
              textAlign: TextAlign.center,
              style: theme.textTheme.bodySmall,
            ),
          ],
        ),
      ),
    );
  }
}

class _ErrorBanner extends StatelessWidget {
  const _ErrorBanner({required this.message});
  final String message;

  @override
  Widget build(BuildContext context) {
    final scheme = Theme.of(context).colorScheme;
    return Semantics(
      liveRegion: true,
      label: 'Error: $message',
      child: Container(
        key: const Key('error-banner'),
        padding: const EdgeInsets.all(12),
        decoration: BoxDecoration(
          color: scheme.errorContainer,
          borderRadius: BorderRadius.circular(12),
        ),
        child: Row(
          children: [
            Icon(Icons.error_outline, color: scheme.onErrorContainer),
            const SizedBox(width: 8),
            Expanded(
              child: Text(
                message,
                style: TextStyle(color: scheme.onErrorContainer),
              ),
            ),
          ],
        ),
      ),
    );
  }
}

class _LoadingCard extends StatelessWidget {
  const _LoadingCard({required this.label});
  final String label;

  @override
  Widget build(BuildContext context) {
    return Semantics(
      key: const Key('ocr-loading'),
      liveRegion: true,
      label: label,
      child: Card(
        child: Padding(
          padding: const EdgeInsets.all(16),
          child: Row(
            children: [
              const SizedBox(
                width: 22,
                height: 22,
                child: CircularProgressIndicator(strokeWidth: 2.5),
              ),
              const SizedBox(width: 14),
              Expanded(child: Text(label)),
            ],
          ),
        ),
      ),
    );
  }
}

class _ResultSection extends StatelessWidget {
  const _ResultSection({required this.result, required this.response});
  final PipelineResult result;
  final OcrFirstResponse response;

  @override
  Widget build(BuildContext context) {
    final theme = Theme.of(context);
    final reading = response.meterReading;
    final serial = response.serialNumber;
    return Column(
      crossAxisAlignment: CrossAxisAlignment.stretch,
      children: [
        Row(
          children: [
            Expanded(
              child: Semantics(
                liveRegion: true,
                label: 'Overall status: ${response.status}',
                child: Align(
                  alignment: Alignment.centerLeft,
                  child: _StatusChip(
                    key: const Key('overall-status'),
                    label: response.status,
                    color: _overallColor(response.status),
                  ),
                ),
              ),
            ),
            Text(
              'on-device OCR',
              style: theme.textTheme.labelSmall?.copyWith(color: theme.colorScheme.outline),
            ),
          ],
        ),
        const SizedBox(height: 10),
        _ValueCard(
          key: const Key('reading-card'),
          title: 'Meter reading',
          icon: Icons.speed_outlined,
          accent: readingBoxColor,
          status: reading.status,
          value: reading.value,
          confidence: reading.confidence,
          semanticsLabel: reading.detected
              ? 'Meter reading: ${reading.value}, status ${reading.status}, confidence ${(reading.confidence * 100).round()} percent'
              : 'Meter reading: ${_statusText(reading.status)}',
          valueKey: const Key('reading-value'),
          subtitle: reading.detected
              ? 'Integer ${reading.integerPart ?? '—'} · Decimal ${reading.fractionalPart ?? '—'}'
              : _statusHint(reading.status),
        ),
        const SizedBox(height: 10),
        _ValueCard(
          key: const Key('serial-card'),
          title: 'Serial number',
          icon: Icons.tag_outlined,
          accent: serialBoxColor,
          status: serial.status,
          value: serial.value,
          confidence: serial.confidence,
          semanticsLabel: serial.detected
              ? 'Serial number: ${serial.value}, status ${serial.status}, confidence ${(serial.confidence * 100).round()} percent'
              : 'Serial number: ${_statusText(serial.status)}',
          valueKey: const Key('serial-value'),
          subtitle: serial.detected
              ? '14-digit serial pattern validated'
              : _statusHint(serial.status),
        ),
        const SizedBox(height: 10),
        _ResultDetails(result: result, response: response),
      ],
    );
  }
}

Color _overallColor(String status) {
  switch (status) {
    case 'SUCCESS':
      return const Color(0xFF22C55E);
    case 'PARTIAL':
      return const Color(0xFFF59E0B);
    case 'NO_RESULT':
      return const Color(0xFF94A3B8);
    default:
      return const Color(0xFFEF4444);
  }
}

Color _fieldStatusColor(String status) {
  switch (status) {
    case 'DETECTED':
      return const Color(0xFF22C55E);
    case 'UNCERTAIN':
      return const Color(0xFFF59E0B);
    default:
      return const Color(0xFF94A3B8);
  }
}

String _statusText(String status) {
  switch (status) {
    case 'DETECTED':
      return 'Detected';
    case 'UNCERTAIN':
      return 'Not confirmed';
    case 'NOT_FOUND':
      return 'Not found';
    default:
      return status;
  }
}

String _statusHint(String status) {
  switch (status) {
    case 'UNCERTAIN':
      return 'The text could not be confirmed reliably; review the image.';
    case 'NOT_FOUND':
      return 'No reliable value was found in this image.';
    default:
      return '';
  }
}

class _StatusChip extends StatelessWidget {
  const _StatusChip({super.key, required this.label, required this.color});
  final String label;
  final Color color;

  @override
  Widget build(BuildContext context) {
    return Container(
      padding: const EdgeInsets.symmetric(horizontal: 12, vertical: 6),
      decoration: BoxDecoration(
        color: color.withValues(alpha: 0.16),
        borderRadius: BorderRadius.circular(999),
        border: Border.all(color: color.withValues(alpha: 0.7)),
      ),
      child: Text(
        label,
        style: TextStyle(color: color, fontWeight: FontWeight.w700, letterSpacing: 0.5),
      ),
    );
  }
}

class _ValueCard extends StatelessWidget {
  const _ValueCard({
    super.key,
    required this.title,
    required this.icon,
    required this.accent,
    required this.status,
    required this.value,
    required this.confidence,
    required this.subtitle,
    required this.semanticsLabel,
    required this.valueKey,
  });

  final String title;
  final IconData icon;
  final Color accent;
  final String status;
  final String? value;
  final double confidence;
  final String subtitle;
  final String semanticsLabel;
  final Key valueKey;

  @override
  Widget build(BuildContext context) {
    final theme = Theme.of(context);
    final detected = status == 'DETECTED' && value != null && value!.isNotEmpty;
    final shown = detected ? value! : _statusText(status);
    return Semantics(
      container: true,
      label: semanticsLabel,
      child: Card(
        child: Padding(
          padding: const EdgeInsets.all(16),
          child: Column(
            crossAxisAlignment: CrossAxisAlignment.start,
            children: [
              Row(
                children: [
                  Icon(icon, size: 18, color: accent),
                  const SizedBox(width: 8),
                  Expanded(
                    child: Text(title, style: theme.textTheme.titleSmall),
                  ),
                  _StatusChip(label: status, color: _fieldStatusColor(status)),
                ],
              ),
              const SizedBox(height: 10),
              ExcludeSemantics(
                child: Text(
                  shown,
                  key: valueKey,
                  style: theme.textTheme.headlineMedium?.copyWith(
                    fontWeight: detected ? FontWeight.w700 : FontWeight.w500,
                    color: detected ? theme.colorScheme.onSurface : theme.colorScheme.onSurfaceVariant,
                    fontFeatures: const [FontFeature.tabularFigures()],
                  ),
                ),
              ),
              const SizedBox(height: 6),
              ExcludeSemantics(
                child: Text(
                  subtitle,
                  style: theme.textTheme.bodySmall?.copyWith(color: theme.colorScheme.onSurfaceVariant),
                ),
              ),
              const SizedBox(height: 10),
              ExcludeSemantics(
                child: Row(
                  children: [
                    Expanded(
                      child: ClipRRect(
                        borderRadius: BorderRadius.circular(4),
                        child: LinearProgressIndicator(
                          value: confidence.clamp(0.0, 1.0),
                          minHeight: 6,
                          backgroundColor: theme.colorScheme.surfaceContainerHighest,
                          color: _fieldStatusColor(status),
                        ),
                      ),
                    ),
                    const SizedBox(width: 10),
                    Text(
                      'confidence ${(confidence * 100).toStringAsFixed(0)}%',
                      style: theme.textTheme.labelSmall,
                    ),
                  ],
                ),
              ),
            ],
          ),
        ),
      ),
    );
  }
}

class _ResultDetails extends StatelessWidget {
  const _ResultDetails({required this.result, required this.response});
  final PipelineResult result;
  final OcrFirstResponse response;

  @override
  Widget build(BuildContext context) {
    final theme = Theme.of(context);
    final quality = response.quality;
    final rotation = response.orientation.rotation;
    final orientationConfidence = response.orientation.confidence;
    final warnings = quality.warnings;
    final rows = <(String, String)>[
      ('Schema', response.schemaVersion),
      ('Orientation', '$rotation° (confidence ${(orientationConfidence * 100).toStringAsFixed(0)}%)'),
      ('Quality', quality.status + (warnings.isEmpty ? '' : ' — ${warnings.join(', ')}')),
      ('Engine', '${result.modelName} · ${result.configVersion}'),
      if (result.timingsMs['total_ms'] != null)
        ('Time', '${(result.timingsMs['total_ms']! / 1000).toStringAsFixed(2)} s on device'),
    ];
    return Card(
      child: ExpansionTile(
        key: const Key('details-tile'),
        initiallyExpanded: false,
        leading: const Icon(Icons.info_outline),
        title: Text('Details', style: theme.textTheme.titleSmall),
        childrenPadding: const EdgeInsets.fromLTRB(16, 0, 16, 16),
        children: [
          for (final row in rows)
            Padding(
              padding: const EdgeInsets.symmetric(vertical: 4),
              child: Row(
                crossAxisAlignment: CrossAxisAlignment.start,
                children: [
                  SizedBox(
                    width: 96,
                    child: Text(row.$1, style: theme.textTheme.labelMedium),
                  ),
                  Expanded(
                    child: Text(row.$2, style: theme.textTheme.bodySmall),
                  ),
                ],
              ),
            ),
          if (result.readingPolicyReasons.isNotEmpty)
            Padding(
              padding: const EdgeInsets.only(top: 6),
              child: Text(
                'Reading policy notes: ${result.readingPolicyReasons.join(', ')}',
                style: theme.textTheme.bodySmall,
              ),
            ),
          if (result.readingReasons.isNotEmpty || result.serialReasons.isNotEmpty)
            Padding(
              padding: const EdgeInsets.only(top: 6),
              child: Text(
                'Signals · reading: ${result.readingReasons.join(', ').isEmpty ? '—' : result.readingReasons.join(', ')}'
                ' · serial: ${result.serialReasons.join(', ').isEmpty ? '—' : result.serialReasons.join(', ')}',
                style: theme.textTheme.bodySmall?.copyWith(color: theme.colorScheme.onSurfaceVariant),
              ),
            ),
        ],
      ),
    );
  }
}

/// Draws detected reading/serial boxes mapped from ORIGINAL_FRAME pixels onto
/// the fitted preview. Boxes come from the validated public response only.
class OcrBoxOverlayPainter extends CustomPainter {
  OcrBoxOverlayPainter({
    required this.readingBox,
    required this.serialBox,
    required this.imageWidth,
    required this.imageHeight,
  });

  final OcrFirstBox? readingBox;
  final OcrFirstBox? serialBox;
  final double imageWidth;
  final double imageHeight;

  @override
  void paint(Canvas canvas, Size size) {
    if (imageWidth <= 0 || imageHeight <= 0) return;
    final sx = size.width / imageWidth;
    final sy = size.height / imageHeight;
    void drawBox(OcrFirstBox? box, Color color, String label) {
      if (box == null) return;
      final rect = Rect.fromLTWH(box.x * sx, box.y * sy, box.width * sx, box.height * sy);
      if (rect.width <= 0 || rect.height <= 0) return;
      final paint = Paint()
        ..color = color
        ..style = PaintingStyle.stroke
        ..strokeWidth = 2.5;
      canvas.drawRRect(RRect.fromRectAndRadius(rect, const Radius.circular(4)), paint);
      final painter = TextPainter(
        text: TextSpan(
          text: label,
          style: TextStyle(
            color: const Color(0xFF06110E),
            fontSize: 11,
            fontWeight: FontWeight.w700,
            backgroundColor: color,
          ),
        ),
        textDirection: TextDirection.ltr,
      )..layout();
      final labelY = rect.top - painter.height - 3 < 0 ? rect.top + 3 : rect.top - painter.height - 3;
      final labelX = rect.left.clamp(0.0, (size.width - painter.width).clamp(0.0, size.width));
      painter.paint(canvas, Offset(labelX, labelY));
    }

    drawBox(readingBox, readingBoxColor, 'READING');
    drawBox(serialBox, serialBoxColor, 'SERIAL');
  }

  @override
  bool shouldRepaint(covariant OcrBoxOverlayPainter oldDelegate) =>
      oldDelegate.readingBox != readingBox ||
      oldDelegate.serialBox != serialBox ||
      oldDelegate.imageWidth != imageWidth ||
      oldDelegate.imageHeight != imageHeight;
}
