"""Anonymous spatial evidence and conservative classification-path screening."""

import math
import re


FIELDS = ('affines', 'inverse_affines', 'forward_grid', 'inverse_grid', 'atlas', 'roi', 'gradients', 'supervision')
ISSUES = ('empty_roi_support', 'zero_classification_path', 'classification_gradient_underflow',
          'missing_classification_connection', 'nonfinite_classification_gradient')


def numeric(value):
    return type(value) in (int, float) and math.isfinite(value)


def select(value, numbers=(), booleans=()):
    if not isinstance(value, dict):
        return {}
    return {**{key: value[key] for key in numbers if numeric(value.get(key))},
            **{key: value[key] for key in booleans if type(value.get(key)) is bool}}


def gradient_state(value):
    count, observed = value.get('tensor_count'), value.get('observed_tensors')
    if type(count) is not int or count <= 0 or type(observed) is not int or not 0 <= observed <= count:
        return 'unmeasured'
    if observed < count:
        return 'disconnected' if observed == 0 else 'partially_disconnected'
    if value.get('finite') is False:
        return 'nonfinite'
    nonzero = value.get('nonzero_elements')
    if value.get('finite') is not True or type(nonzero) is not int or nonzero < 0:
        return 'unmeasured'
    if nonzero == 0 and value.get('l1') == 0 and value.get('l2') == 0:
        return 'connected_zero'
    if nonzero > 0:
        return 'connected_nonzero'
    return 'inconsistent'


def gradient(value, scaled=False):
    result = select(value, ('tensor_count', 'observed_tensors', 'nonzero_elements', 'l1', 'l2', 'scale'), ('finite',))
    result['state'] = gradient_state(result)
    if scaled and not (numeric(result.get('scale')) and result['scale'] > 1):
        result['state'] = 'unmeasured'
    return result


def case_context(case):
    result = {}
    for key in ('affines', 'inverse_affines'):
        if isinstance(case.get(key), list):
            result[key] = []
            for value in case[key][:8]:
                item = select(value, ('determinant',), ('finite',))
                singular = value.get('singular_values') if isinstance(value, dict) else None
                if isinstance(singular, list) and len(singular) == 3 and all(numeric(x) and x >= 0 for x in singular):
                    item['singular_values'] = singular
                result[key].append(item)
    for key in ('forward_grid', 'inverse_grid'):
        if key in case:
            result[key] = {name: value for name, value in select(case[key], ('finite_fraction', 'out_of_bounds_fraction')).items()
                           if 0 <= value <= 1}
    if 'atlas' in case:
        result['atlas'] = select(case['atlas'], ('hard_nonbackground_fraction', 'mean_nonbackground_probability',
                                 'regions_with_mass_above_1e_6', 'foreground_region_count'), ('finite',))
    if isinstance(case.get('roi'), dict):
        result['roi'] = {key: select(case['roi'].get(key), ('elements', 'nonzero_elements'), ('finite',))
                         for key in ('input', 'features') if key in case['roi']}
    if isinstance(case.get('gradients'), dict):
        result['gradients'] = {}
        for key in ('input', 'ext_net', 'reg_net'):
            value = case['gradients'].get(key)
            if isinstance(value, dict):
                result['gradients'][key] = {name: gradient(value.get(name), scaled=name == 'scaled')
                    for name in ('raw', 'scaled', 'normalized_ce_direction')}
    result.update(select(case, (), ('classification_loss_finite', 'normalized_direction_available')))
    supervision = case.get('supervision')
    if isinstance(supervision, dict):
        paths = supervision.get('gradients', {})
        result['supervision'] = {
            'losses': select(supervision.get('losses'), ('total', 'prediction', 'target')),
            **select(supervision, ('target_foreground_fraction',)),
            'gradients': {}}
        if isinstance(paths, dict):
            for name in ('input', 'ext_net', 'reg_net', 'seg_net'):
                value = paths.get(name)
                if isinstance(value, dict):
                    result['supervision']['gradients'][name] = {
                        **{key: gradient(value.get(key)) for key in ('total', 'prediction', 'target')},
                        **select(value, ('prediction_target_cosine', 'chain_rule_residual_l2',
                                          'chain_rule_relative_residual'))}
    return result


def context(report):
    cases = report.get('cases', [])
    if not isinstance(cases, list) or not any(isinstance(case, dict) and any(key in case for key in FIELDS) for case in cases):
        return None
    checkpoint = report.get('checkpoint_sha256')
    return {'scope': 'Read-only spatial diagnosis; no automatic training changes',
            'dataset': report.get('dataset') if report.get('dataset') in ('hcp', 'abcd', 'aomic', 'abide', 'adhd') else None,
            'fold': report.get('fold') if type(report.get('fold')) is int and report['fold'] in range(1, 6) else None,
            'checkpoint_sha256': checkpoint if isinstance(checkpoint, str) and re.fullmatch('[a-f0-9]{64}', checkpoint) else None,
            'spatial_diagnostic': {'mode': report.get('mode') if report.get('mode') in ('train', 'eval') else None,
                                   'device': report.get('device') if report.get('device') in ('cpu', 'cuda') else None,
                                   'selection': report.get('selection') if report.get('selection') in
                                       ('fixed_training_ordinals', 'recorded_training_order_next_positions') else None},
            'evidence': [{'id': f'probe_{index}', 'spatial': case_context(case)}
                         for index, case in enumerate(cases[:32]) if isinstance(case, dict)]}


def screening(spatial):
    issues = set()
    atlas, roi = spatial.get('atlas', {}), spatial.get('roi', {}).get('input', {})
    if (atlas.get('finite') is True and atlas.get('hard_nonbackground_fraction') == 0
            and atlas.get('mean_nonbackground_probability') == 0
            and atlas.get('regions_with_mass_above_1e_6') == 0
            and type(atlas.get('foreground_region_count')) is int and atlas['foreground_region_count'] > 0
            and roi.get('finite') is True and type(roi.get('elements')) is int and roi['elements'] > 0
            and roi.get('nonzero_elements') == 0):
        issues.add('empty_roi_support')
    if any(spatial.get(key, {}).get('out_of_bounds_fraction', 0) > .5 for key in ('forward_grid', 'inverse_grid')):
        issues.add('geometry_warning')
    for values in spatial.get('gradients', {}).values():
        raw, scaled, direction = (values.get(name, {}).get('state', 'unmeasured')
                                   for name in ('raw', 'scaled', 'normalized_ce_direction'))
        if raw in ('disconnected', 'partially_disconnected'):
            issues.add('missing_classification_connection')
        elif raw == 'nonfinite':
            issues.add('nonfinite_classification_gradient')
        elif raw == 'connected_zero':
            if 'connected_nonzero' in (scaled, direction):
                issues.add('classification_gradient_underflow')
            elif scaled == 'connected_zero' and direction in ('connected_zero', 'unmeasured'):
                issues.add('zero_classification_path')
    return issues
