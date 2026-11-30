import copy
import json
import tempfile
import unittest

from unibrain_agent.agents import Agent
from unibrain_agent.training_diagnosis import diagnostic_context, qualification_cases, review, screening_issues


def gradient(nonzero=0, observed=2):
    return {'tensor_count': 2, 'observed_tensors': observed, 'finite': True,
            'nonzero_elements': nonzero, 'l1': float(nonzero), 'l2': float(nonzero)}


def spatial_case():
    return {'inverse_grid': {'finite_fraction': 1., 'out_of_bounds_fraction': 1.},
            'atlas': {'finite': True, 'hard_nonbackground_fraction': 0., 'mean_nonbackground_probability': 0.,
                      'regions_with_mass_above_1e_6': 0, 'foreground_region_count': 116},
            'roi': {'input': {'elements': 100, 'nonzero_elements': 0, 'finite': True}},
            'gradients': {'reg_net': {'raw': gradient(), 'scaled': {'scale': 1e20, **gradient()},
                                      'normalized_ce_direction': None}}}


class SpatialDiagnosisTests(unittest.TestCase):
    def test_supervision_partials_reach_agent_without_classification_flags(self):
        case = {'supervision': {'losses': {'total': .2, 'prediction': .2, 'target': .2},
            'private_id': 'hidden_subject', 'gradients': {'reg_net': {
                'total': gradient(1), 'prediction': gradient(observed=0), 'target': gradient(1),
                'chain_rule_relative_residual': 0., 'private_path': '/private/subject'},
                'unknown_module': {'private': 'hidden_subject'}}}}
        context = diagnostic_context({'cases': [case]})
        measured = context['evidence'][0]['spatial']['supervision']
        self.assertEqual(measured['gradients']['reg_net']['prediction']['state'], 'disconnected')
        self.assertEqual(measured['gradients']['reg_net']['target']['state'], 'connected_nonzero')
        self.assertEqual(screening_issues(context), [])
        self.assertNotIn('private', json.dumps(context))
        self.assertNotIn('hidden_subject', json.dumps(context))
        self.assertNotIn('unknown_module', measured['gradients'])
        with tempfile.TemporaryDirectory() as folder:
            result = review(Agent('rules', folder, lambda *a, **kw: None), context)
        self.assertEqual(result['evidence_ids'], ['probe_0'])
        self.assertFalse(result['automatic_changes_applied'])

    def issues(self, case):
        return screening_issues(diagnostic_context({'cases': [case]}))

    def test_exact_empty_support_and_measured_zero_paths_are_advisory_only(self):
        context = diagnostic_context({'cases': [spatial_case()]})
        self.assertEqual(screening_issues(context), ['empty_roi_support', 'geometry_warning', 'zero_classification_path'])
        self.assertEqual(context['evidence'][0]['spatial']['gradients']['reg_net']['normalized_ce_direction']['state'], 'unmeasured')
        with tempfile.TemporaryDirectory() as folder:
            result = review(Agent('rules', folder, lambda *args, **kwargs: None), context)
        self.assertEqual(result['next_action'], 'inspect_geometry')
        self.assertFalse(result['automatic_changes_applied'])
        self.assertEqual(result['evidence_ids'], ['probe_0'])

    def test_almost_empty_atlas_with_nonzero_gradients_only_warns_about_geometry(self):
        case = spatial_case()
        case['inverse_grid']['out_of_bounds_fraction'] = .999715
        case['atlas'].update(mean_nonbackground_probability=1e-8, regions_with_mass_above_1e_6=1)
        case['roi']['input']['nonzero_elements'] = 100
        case['gradients']['reg_net']['raw'] = gradient(1)
        self.assertEqual(self.issues(case), ['geometry_warning'])

    def test_recovered_ce_direction_is_not_a_persistently_zero_path(self):
        case = {'gradients': {'reg_net': {'raw': gradient(), 'scaled': gradient(),
                                         'normalized_ce_direction': gradient(1)}}}
        self.assertEqual(self.issues(case), ['classification_gradient_underflow'])
        case['gradients']['reg_net']['normalized_ce_direction'] = None
        case['gradients']['reg_net']['scaled'] = {'scale': 1e20, **gradient(1)}
        self.assertEqual(self.issues(case), ['classification_gradient_underflow'])

    def test_missing_gradients_are_not_connected_zero_or_underflow(self):
        case = {'gradients': {'input': {'raw': gradient(observed=0), 'scaled': gradient(observed=0)}}}
        self.assertEqual(self.issues(case), ['missing_classification_connection'])
        case['gradients']['input'] = {'raw': gradient()}
        self.assertEqual(self.issues(case), [])
        case['gradients']['input']['scaled'] = gradient()
        self.assertEqual(self.issues(case), [])
        case['gradients']['input']['raw']['finite'] = False
        self.assertEqual(self.issues(case), ['nonfinite_classification_gradient'])

    def test_reported_boolean_zero_cannot_override_nonzero_or_missing_measurements(self):
        case = {'gradients': {'input': {'raw': {**gradient(1), 'exact_zero': True, 'all_connected': True},
                                       'scaled': gradient()}}}
        self.assertEqual(self.issues(case), [])
        case['gradients']['input']['raw'] = {'exact_zero': True, 'finite': True}
        self.assertEqual(self.issues(case), [])

    def test_language_model_cannot_flag_empty_roi_without_the_required_measurements(self):
        class UnsupportedAgent:
            def decide(self, *args, **kwargs):
                return {'issues': ['empty_roi_support'], 'evidence_ids': ['probe_0']}
        context = diagnostic_context({'cases': [{'inverse_grid': {'out_of_bounds_fraction': .99}}]})
        with self.assertRaisesRegex(ValueError, 'unsupported by measurements'):
            review(UnsupportedAgent(), context)

    def test_empty_support_requires_all_measurements_not_only_a_background_argmax(self):
        for removed in ('finite', 'mean_nonbackground_probability', 'foreground_region_count'):
            case = spatial_case()
            del case['atlas'][removed]
            self.assertNotIn('empty_roi_support', self.issues(case))
        case = spatial_case()
        case['atlas']['finite'] = False
        self.assertNotIn('empty_roi_support', self.issues(case))

    def test_nested_privacy_allowlist_accepts_only_measurements_and_generated_ids(self):
        case = spatial_case()
        case.update(id='private-subject', path='/private/data', logits=[1., 2.],
                    affines=[{'finite': True, 'determinant': 1., 'singular_values': [1., 1., 1.], 'path': '/private/source'}])
        case['atlas']['subject_id'] = 'private-subject'
        case['roi']['input']['notes'] = 'private metadata'
        case['gradients']['reg_net']['raw']['l1'] = '/private/numeric-slot'
        report = {'dataset': 'private-subject', 'checkpoint_sha256': '/private/checkpoint',
                  'operator_evidence': {'private': '/private/case'}, 'cases': [case]}
        before = copy.deepcopy(report)
        context = diagnostic_context(report)
        encoded = json.dumps(context, allow_nan=False)
        self.assertNotIn('private', encoded)
        self.assertNotIn('logits', encoded)
        self.assertEqual(context['evidence'][0]['id'], 'probe_0')
        self.assertEqual(report, before)
        self.assertEqual(context['evidence'][0]['spatial']['affines'][0]['singular_values'], [1., 1., 1.])
        self.assertEqual(len(qualification_cases()), 6)
