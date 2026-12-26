import 'package:flutter/material.dart';

import '../models/analysis_result.dart';

/// Displays the key fields of the engine output plus the complete raw JSON.
class ResultCard extends StatelessWidget {
  const ResultCard({super.key, required this.result});

  final AnalysisResult result;

  @override
  Widget build(BuildContext context) {
    final theme = Theme.of(context);
    final accepted = result.isAccepted;
    final statusColor = accepted ? Colors.green.shade700 : Colors.orange.shade800;

    return Column(
      crossAxisAlignment: CrossAxisAlignment.stretch,
      children: [
        Card(
          child: Padding(
            padding: const EdgeInsets.all(16),
            child: Column(
              crossAxisAlignment: CrossAxisAlignment.stretch,
              children: [
                Row(
                  children: [
                    Icon(
                      accepted ? Icons.check_circle : Icons.warning_amber_rounded,
                      color: statusColor,
                    ),
                    const SizedBox(width: 8),
                    Expanded(
                      child: Text(
                        'نتیجه موتور',
                        style: theme.textTheme.titleMedium,
                      ),
                    ),
                    Chip(
                      label: Text(
                        result.status.isEmpty ? '-' : result.status,
                        style: TextStyle(color: statusColor),
                      ),
                      side: BorderSide(color: statusColor),
                      backgroundColor: Colors.transparent,
                    ),
                  ],
                ),
                const Divider(height: 24),
                _ResultRow(label: 'مقدار نمایشگر', value: _orDash(result.displayValue)),
                _ResultRow(label: 'ارقام', value: _orDash(result.displayDigits)),
                _ResultRow(label: 'روش', value: _orDash(result.displayMethod)),
                _ResultRow(
                  label: 'اطمینان نمایشگر',
                  value: _percent(result.displayConfidence),
                ),
                _ResultRow(label: 'شماره سریال', value: _orDash(result.serialValue)),
                _ResultRow(
                  label: 'اطمینان سریال',
                  value: _percent(result.serialConfidence),
                ),
                _ResultRow(
                  label: 'اطمینان کل',
                  value: _percent(result.inferenceConfidence),
                ),
                _ResultRow(label: 'action', value: _orDash(result.action)),
                _ResultRow(label: 'message_code', value: _orDash(result.messageCode)),
                _ResultRow(
                  label: 'هشدارها',
                  value: result.warnings.isEmpty ? '-' : result.warnings.join('، '),
                ),
                _ResultRow(
                  label: 'زمان کل',
                  value: result.totalMs == null
                      ? '-'
                      : '${result.totalMs!.toStringAsFixed(0)} ms',
                ),
              ],
            ),
          ),
        ),
        const SizedBox(height: 12),
        Card(
          child: Padding(
            padding: const EdgeInsets.all(16),
            child: Column(
              crossAxisAlignment: CrossAxisAlignment.stretch,
              children: [
                Text('خروجی کامل JSON', style: theme.textTheme.titleMedium),
                const SizedBox(height: 12),
                Container(
                  padding: const EdgeInsets.all(12),
                  decoration: BoxDecoration(
                    color: theme.colorScheme.surfaceContainerHighest,
                    borderRadius: BorderRadius.circular(8),
                  ),
                  child: Directionality(
                    textDirection: TextDirection.ltr,
                    child: SelectableText(
                      result.prettyJson,
                      style: const TextStyle(
                        fontFamily: 'monospace',
                        fontSize: 12,
                        height: 1.35,
                      ),
                    ),
                  ),
                ),
              ],
            ),
          ),
        ),
      ],
    );
  }

  static String _orDash(String value) => value.isEmpty ? '-' : value;

  static String _percent(double? value) =>
      value == null ? '-' : value.toStringAsFixed(4);
}

class _ResultRow extends StatelessWidget {
  const _ResultRow({required this.label, required this.value});

  final String label;
  final String value;

  @override
  Widget build(BuildContext context) {
    final theme = Theme.of(context);
    return Padding(
      padding: const EdgeInsets.symmetric(vertical: 4),
      child: Row(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: [
          SizedBox(
            width: 130,
            child: Text(
              label,
              style: theme.textTheme.bodyMedium?.copyWith(
                color: theme.colorScheme.onSurfaceVariant,
              ),
            ),
          ),
          Expanded(
            child: Directionality(
              textDirection: TextDirection.ltr,
              child: SelectableText(
                value,
                style: theme.textTheme.bodyMedium?.copyWith(
                  fontWeight: FontWeight.w600,
                ),
              ),
            ),
          ),
        ],
      ),
    );
  }
}
