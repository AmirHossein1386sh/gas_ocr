import 'dart:typed_data';

import 'package:flutter/material.dart';
import 'package:image_picker/image_picker.dart';

import '../models/analysis_result.dart';
import '../services/engine_service.dart';
import '../widgets/result_card.dart';

enum _EnginePhase { starting, ready, failed }

/// Simple single-screen UI: camera/gallery pick, engine output display.
class HomePage extends StatefulWidget {
  const HomePage({super.key, this.engine});

  /// Injectable for tests; defaults to the native Kotlin/ONNX service.
  final EngineClient? engine;

  @override
  State<HomePage> createState() => _HomePageState();
}

class _HomePageState extends State<HomePage> {
  late final EngineClient _engine;
  final ImagePicker _picker = ImagePicker();

  _EnginePhase _phase = _EnginePhase.starting;
  String? _engineError;
  Uint8List? _imageBytes;
  String? _fileName;
  AnalysisResult? _result;
  String? _analysisError;
  bool _analyzing = false;

  @override
  void initState() {
    super.initState();
    _engine = widget.engine ?? NativeEngineService();
    WidgetsBinding.instance.addPostFrameCallback((_) => _boot());
  }

  Future<void> _boot() async {
    setState(() {
      _phase = _EnginePhase.starting;
      _engineError = null;
    });
    try {
      _engine.start();
      await _engine.waitUntilReady();
      if (!mounted) return;
      setState(() => _phase = _EnginePhase.ready);
    } catch (error) {
      if (!mounted) return;
      setState(() {
        _phase = _EnginePhase.failed;
        _engineError = error.toString();
      });
    }
  }

  Future<void> _pickAndAnalyze(ImageSource source) async {
    try {
      final picked = await _picker.pickImage(source: source);
      if (picked == null) return;
      final bytes = await picked.readAsBytes();
      if (!mounted) return;
      setState(() {
        _imageBytes = bytes;
        _fileName = picked.name;
        _result = null;
        _analysisError = null;
      });
      await _analyze();
    } catch (error) {
      if (!mounted) return;
      setState(() => _analysisError = 'خطا در انتخاب تصویر: $error');
    }
  }

  Future<void> _analyze() async {
    final bytes = _imageBytes;
    if (bytes == null || _analyzing) return;
    setState(() {
      _analyzing = true;
      _analysisError = null;
    });
    try {
      final result = await _engine.analyze(bytes);
      if (!mounted) return;
      setState(() => _result = result);
    } catch (error) {
      if (!mounted) return;
      setState(() => _analysisError = error.toString());
    } finally {
      if (mounted) setState(() => _analyzing = false);
    }
  }

  @override
  Widget build(BuildContext context) {
    final theme = Theme.of(context);
    final engineReady = _phase == _EnginePhase.ready;
    final buttonsEnabled = engineReady && !_analyzing;

    return Scaffold(
      appBar: AppBar(
        title: const Text('آزمایشگاه OCR کنتور گاز'),
        centerTitle: true,
      ),
      body: SafeArea(
        child: ListView(
          padding: const EdgeInsets.all(16),
          children: [
            _buildEngineStatus(theme),
            const SizedBox(height: 16),
            Row(
              children: [
                Expanded(
                  child: FilledButton.icon(
                    onPressed: buttonsEnabled
                        ? () => _pickAndAnalyze(ImageSource.camera)
                        : null,
                    icon: const Icon(Icons.camera_alt),
                    label: const Text('دوربین'),
                  ),
                ),
                const SizedBox(width: 12),
                Expanded(
                  child: FilledButton.tonalIcon(
                    onPressed: buttonsEnabled
                        ? () => _pickAndAnalyze(ImageSource.gallery)
                        : null,
                    icon: const Icon(Icons.photo_library),
                    label: const Text('گالری'),
                  ),
                ),
              ],
            ),
            if (_imageBytes != null) ...[
              const SizedBox(height: 16),
              Card(
                clipBehavior: Clip.antiAlias,
                child: Column(
                  crossAxisAlignment: CrossAxisAlignment.stretch,
                  children: [
                    Padding(
                      padding: const EdgeInsets.fromLTRB(12, 10, 12, 6),
                      child: Row(
                        children: [
                          const Icon(Icons.image_outlined, size: 18),
                          const SizedBox(width: 8),
                          Expanded(
                            child: Text(
                              _fileName ?? 'تصویر انتخاب‌شده',
                              overflow: TextOverflow.ellipsis,
                              style: theme.textTheme.bodySmall,
                            ),
                          ),
                          Text(
                            _formatBytes(_imageBytes!.length),
                            style: theme.textTheme.bodySmall,
                          ),
                        ],
                      ),
                    ),
                    ConstrainedBox(
                      constraints: const BoxConstraints(maxHeight: 260),
                      child: Image.memory(
                        _imageBytes!,
                        fit: BoxFit.contain,
                        gaplessPlayback: true,
                      ),
                    ),
                    Padding(
                      padding: const EdgeInsets.all(12),
                      child: OutlinedButton.icon(
                        onPressed: buttonsEnabled ? _analyze : null,
                        icon: const Icon(Icons.refresh),
                        label: const Text('تحلیل دوباره'),
                      ),
                    ),
                  ],
                ),
              ),
            ],
            if (_analyzing) ...[
              const SizedBox(height: 16),
              const LinearProgressIndicator(),
              const SizedBox(height: 8),
              Text(
                'در حال تحلیل تصویر با موتور بومی...',
                style: theme.textTheme.bodyMedium,
              ),
            ],
            if (_analysisError != null) ...[
              const SizedBox(height: 16),
              _buildAnalysisError(theme),
            ],
            if (_result != null) ...[
              const SizedBox(height: 16),
              ResultCard(result: _result!),
            ],
          ],
        ),
      ),
    );
  }

  Widget _buildEngineStatus(ThemeData theme) {
    switch (_phase) {
      case _EnginePhase.starting:
        return Card(
          child: Padding(
            padding: const EdgeInsets.all(16),
            child: Row(
              children: [
                const SizedBox(
                  width: 20,
                  height: 20,
                  child: CircularProgressIndicator(strokeWidth: 2),
                ),
                const SizedBox(width: 12),
                Expanded(
                  child: Text(
                    'در حال آماده‌سازی موتور OCR (بارگذاری مدل‌ها)...',
                    style: theme.textTheme.bodyMedium,
                  ),
                ),
              ],
            ),
          ),
        );
      case _EnginePhase.ready:
        return Card(
          child: ListTile(
            leading: Icon(Icons.check_circle, color: Colors.green.shade700),
            title: const Text('موتور آماده'),
            subtitle: const Text('موتور بومی Kotlin/ONNX روی دستگاه اجرا می‌شود'),
          ),
        );
      case _EnginePhase.failed:
        return Card(
          child: Padding(
            padding: const EdgeInsets.all(16),
            child: Column(
              crossAxisAlignment: CrossAxisAlignment.stretch,
              children: [
                Row(
                  children: [
                    Icon(Icons.error_outline, color: theme.colorScheme.error),
                    const SizedBox(width: 8),
                    Expanded(
                      child: Text(
                        'موتور آماده نشد',
                        style: theme.textTheme.titleMedium,
                      ),
                    ),
                  ],
                ),
                const SizedBox(height: 8),
                Directionality(
                  textDirection: TextDirection.ltr,
                  child: SelectableText(
                    _engineError ?? '',
                    style: theme.textTheme.bodySmall,
                  ),
                ),
                const SizedBox(height: 12),
                FilledButton.tonalIcon(
                  onPressed: _boot,
                  icon: const Icon(Icons.refresh),
                  label: const Text('تلاش دوباره'),
                ),
              ],
            ),
          ),
        );
    }
  }

  Widget _buildAnalysisError(ThemeData theme) {
    return Card(
      child: Padding(
        padding: const EdgeInsets.all(16),
        child: Column(
          crossAxisAlignment: CrossAxisAlignment.stretch,
          children: [
            Row(
              children: [
                Icon(Icons.error_outline, color: theme.colorScheme.error),
                const SizedBox(width: 8),
                Expanded(
                  child: Text(
                    'تحلیل ناموفق بود',
                    style: theme.textTheme.titleMedium,
                  ),
                ),
              ],
            ),
            const SizedBox(height: 8),
            SelectableText(
              _analysisError ?? '',
              style: theme.textTheme.bodySmall,
            ),
            if (_imageBytes != null) ...[
              const SizedBox(height: 12),
              FilledButton.tonalIcon(
                onPressed: _analyzing ? null : _analyze,
                icon: const Icon(Icons.refresh),
                label: const Text('تلاش دوباره'),
              ),
            ],
          ],
        ),
      ),
    );
  }

  static String _formatBytes(int bytes) {
    if (bytes < 1024) return '$bytes B';
    if (bytes < 1024 * 1024) return '${(bytes / 1024).toStringAsFixed(1)} KB';
    return '${(bytes / (1024 * 1024)).toStringAsFixed(1)} MB';
  }
}
