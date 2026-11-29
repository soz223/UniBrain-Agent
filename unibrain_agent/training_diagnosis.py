"""Evidence-bound advisory review and small diagnostic qualification cases."""

from .paths import PROJECT
from .spatial_diagnosis import ISSUES as SPATIAL_ISSUES, context as spatial_context, screening as spatial_screening

ISSUES = ('target_disagreement', 'invalid_target_mass', 'metric_disagreement',
          'geometry_warning', 'missing_segmentation_gradient', 'insufficient_evidence',
          'generalization_gap', 'unrepresentative_training_probe', 'overconfident_errors',
          'normalization_mode_sensitivity', 'moving_target_shrinkage_risk',
          'segmentation_loss_dice_discordance', 'cross_run_supervision_discordance', *SPATIAL_ISSUES)
SCHEMA = {'type': 'object', 'additionalProperties': False, 'properties': {
    'summary': {'type': 'string'}, 'issues': {'type': 'array', 'items': {'type': 'string', 'enum': list(ISSUES)}},
    'evidence_ids': {'type': 'array', 'items': {'type': 'string'}},
    'next_action': {'type': 'string', 'enum': ['inspect_supervision', 'inspect_geometry', 'inspect_metrics', 'inspect_gradients', 'request_measurement', 'test_cross_subject_reward']},
    'uncertainty': {'type': 'string'}}, 'required': ['summary', 'issues', 'evidence_ids', 'next_action', 'uncertainty']}


def diagnostic_context(report):
    spatial = spatial_context(report)
    if spatial is not None:
        return spatial
    fields = ('segmentation_loss', 'subject_reference_ce', 'subject_foreground_ce',
              'prediction_to_reference', 'prediction_to_training_target', 'training_target_to_reference',
              'identity_template_to_reference', 'metric_absolute_error', 'target_channel_sum_min',
              'target_channel_sum_max', 'target_requires_grad', 'inverse_grid_outside_fraction',
              'affine_determinant', 'segmentation_gradient', 'detached_target_gradient',
              'physical_geometry', 'target_foreground_fraction', 'target_foreground_ce', 'target_background_ce',
              'axis_flip_dice_diagnostic_only', 'subject_tissue_outside_grid_fraction',
              'subject_brain_outside_grid_fraction', 'affine_inverse_roundtrip_max_error')
    return {'scope': 'Read-only checkpoint diagnosis; no automatic training changes',
            'dataset': report.get('dataset'), 'fold': report.get('fold'),
            'checkpoint_sha256': report.get('checkpoint_sha256'),
            'operator_evidence': report.get('operator_evidence', {}),
            'physical_geometry': report.get('physical_geometry', 'Not verified'),
            'metric_contract': {'classes': [1, 2, 3], 'average': 'unweighted foreground class mean',
                                'smoothing': 1e-5, 'both_empty': 'Dice equals one and remains included in the mean'},
            'training_mode_probe': report.get('training_mode_probe'),
            'supervision_trends': report.get('supervision_trends'),
            'normalization_audit': {key: report[key] for key in
                                    ('stored_statistics', 'registration_sample_statistics',
                                     'subjects', 'epoch', 'parameter_updates', 'buffers_unchanged')
                                    if key in report}
                                    if 'registration_sample_statistics' in report else None,
            'generalization_audit': {'summaries': report['summaries'], 'auc_gap': report.get('auc_gap'),
                                    'checkpoint_sha256': report.get('checkpoint_sha256')}
                                    if 'summaries' in report else None,
            'evidence': [{'id': f'probe_{index}', **{key: case[key] for key in fields if key in case}}
                         for index, case in enumerate(report.get('cases', []))],
            'saved_prediction_check': report.get('saved_prediction_check', {})}


def screening_issues(context):
    issues = set()
    rows = context.get('evidence', [])
    generalization = context.get('generalization_audit') or {}
    summary = generalization.get('summaries', {})
    normalization = context.get('normalization_audit') or {}
    trends = context.get('supervision_trends') or {}
    issues.update(value for value in trends.get('issues', []) if value in ISSUES)
    stored = normalization.get('stored_statistics', {}).get('auc')
    sample = normalization.get('registration_sample_statistics', {}).get('auc')
    if (stored is not None and sample is not None and 0 <= stored <= 1 and 0 <= sample <= 1
            and abs(stored - sample) > .1):
        issues.add('normalization_mode_sensitivity')
    if summary:
        gap = generalization.get('auc_gap')
        if gap is not None and gap > .1:
            issues.add('generalization_gap')
        full, probe = summary.get('train_full', {}).get('auc'), summary.get('train_probe', {}).get('auc')
        if full is not None and probe is not None and abs(full - probe) > .1:
            issues.add('unrepresentative_training_probe')
        if summary.get('validation', {}).get('confident_error_fraction', 0) > .1:
            issues.add('overconfident_errors')
    if not rows and not summary and not normalization and not trends:
        return ['insufficient_evidence']
    for row in rows:
        issues.update(spatial_screening(row.get('spatial', {})))
        target = row.get('prediction_to_training_target', {}).get('foreground_macro_dice')
        subject = row.get('prediction_to_reference', {}).get('foreground_macro_dice')
        if target is not None and subject is not None and target > .8 and subject < .4:
            issues.add('target_disagreement')
        if row.get('training_target_to_reference', {}).get('foreground_macro_dice', 1) < .4:
            issues.add('target_disagreement')
        if row.get('target_channel_sum_min', 1) < .999 or row.get('target_channel_sum_max', 1) > 1.001:
            issues.add('invalid_target_mass')
        if row.get('metric_absolute_error', 0) > 1e-5:
            issues.add('metric_disagreement')
        if row.get('inverse_grid_outside_fraction', 0) > .5:
            issues.add('geometry_warning')
        gradient = row.get('segmentation_gradient', {}).get('seg_net')
        if gradient is not None and (not gradient.get('finite') or not gradient.get('nonzero_tensors')):
            issues.add('missing_segmentation_gradient')
    return sorted(issues)


def review(agent, context):
    expected = screening_issues(context)
    result = agent.decide('training_diagnosis', context, SCHEMA,
                          {'summary': 'Deterministic screening only; no language model used.', 'issues': expected,
                           'evidence_ids': [row['id'] for row in context.get('evidence', [])] +
                                           (['generalization_audit'] if context.get('generalization_audit') else []) +
                                           (['normalization_audit'] if context.get('normalization_audit') else []) +
                                           (['supervision_trends'] if context.get('supervision_trends') else []),
                           'next_action': ('inspect_geometry' if 'empty_roi_support' in expected or
                                           (context.get('spatial_diagnostic') and 'geometry_warning' in expected) else
                                           'inspect_gradients' if set(expected) & set(SPATIAL_ISSUES) else
                                           'test_cross_subject_reward' if 'generalization_gap' in expected else 'request_measurement'),
                           'uncertainty': 'Screening flags are not causal proof.'},
                          instructions=(PROJECT / 'prompts/training_diagnosis.md').read_text(encoding='utf-8'))
    allowed = {row['id'] for row in context.get('evidence', [])}
    allowed.update(context.get('operator_evidence', {}))
    allowed.update(key for key in ('training_mode_probe', 'metric_contract', 'saved_prediction_check',
                                  'generalization_audit', 'normalization_audit', 'supervision_trends', 'spatial_diagnostic') if context.get(key))
    if not set(result['evidence_ids']) <= allowed:
        raise ValueError('Diagnosis cited unavailable evidence')
    if (set(result.get('issues', [])) & set(SPATIAL_ISSUES)) - set(expected):
        raise ValueError('Spatial diagnosis flagged an issue unsupported by measurements')
    result['screening_issues'] = expected
    result['screening_agreement'] = set(expected) <= set(result['issues'])
    result['automatic_changes_applied'] = False
    return result


def qualification_cases():
    cases = [({}, ['insufficient_evidence']),
             ({'prediction_to_training_target': {'foreground_macro_dice': .94},
               'prediction_to_reference': {'foreground_macro_dice': .22}}, ['target_disagreement']),
             ({'target_channel_sum_min': 0., 'target_channel_sum_max': 1.}, ['invalid_target_mass']),
             ({'metric_absolute_error': .2}, ['metric_disagreement']),
             ({'inverse_grid_outside_fraction': .8}, ['geometry_warning']),
             ({'segmentation_gradient': {'seg_net': {'finite': True, 'nonzero_tensors': 0}}}, ['missing_segmentation_gradient'])]
    return [({'scope': 'Synthetic qualification fixture; not a real experiment',
              'evidence': [{'id': 'fixture', **row}] if row else []}, expected) for row, expected in cases]


def qualify(agent):
    cases = []
    for context, expected in qualification_cases():
        result = review(agent, context)
        cases.append({'expected': expected, 'result': result, 'passed': set(result['issues']) == set(expected)})
    return {'passed': all(case['passed'] for case in cases), 'cases': cases,
            'scope': 'Six synthetic diagnostic cases; not evidence of general autonomous troubleshooting ability',
            'backend': agent.backend}
