from contextlib import redirect_stdout
from io import StringIO
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from flax import linen as nn
import jax.numpy as jnp
import numpy as np

from flow_cert.experiment import scan_model
from flow_cert.flow import InvalidResidualMap, admissible, transform


def fixed_bound_model():
    return SimpleNamespace(lipschitz_bounds=lambda _: {"liplt": 17.03, "spectral_product": 250.})


class Folded(nn.Module):
    dim: int = 1

    @nn.compact
    def __call__(self, x, t):
        x = nn.Dense(1, use_bias=False, name="spatial_0", dtype=jnp.float32, param_dtype=jnp.float32)(x)
        return nn.Dense(1, use_bias=False, name="spatial_1", dtype=jnp.float32, param_dtype=jnp.float32)(jnp.tanh(x))


class ScanTests(unittest.TestCase):
    def test_sampled_positive_jacobians_do_not_prove_a_global_density(self):
        model = Folded()
        params = {"params": {"spatial_0": {"kernel": jnp.ones((1, 1))},
                             "spatial_1": {"kernel": jnp.full((1, 1), -2.)}}}
        low, high = 1., 2.
        for _ in range(60):
            mid = (low+high)/2
            if mid-2*np.tanh(mid) > 0:
                high = mid
            else:
                low = mid
        root = (low+high)/2
        z = jnp.array([[-root], [root]])
        y, branch_log_q, valid = transform(model, params, z, 1)
        self.assertTrue(bool(valid))
        self.assertFalse(admissible(2., 1))  # The velocity's maximum slope is 2.
        np.testing.assert_allclose(y, 0., atol=5e-7)  # Distinct inputs, same output.
        true_q_at_zero = 1/np.sqrt(2*np.pi)+2*np.exp(-root**2/2)/(np.sqrt(2*np.pi)*abs(1-2/np.cosh(root)**2))
        self.assertGreater(true_q_at_zero, float(jnp.exp(branch_log_q[0])))

    def test_scan_marks_failed_and_uncertified_points_and_completes_flat_curve(self):
        args = SimpleNamespace(step_increment=5, max_inference_steps=None,
                               n_samples=4, batch_size=4, seed=0)
        calls = []

        def fake_survey(model, params, density, n, size, batch, seed, *, allow_uncertified, bound):
            self.assertEqual(bound, 17.03)
            calls.append((n, allow_uncertified))
            if n == 1:
                raise InvalidResidualMap("test failure")
            return np.log(np.array([1., 2., 1., 2.]))

        with patch('flow_cert.experiment.survey', side_effect=fake_survey), redirect_stdout(StringIO()):
            result = scan_model(fixed_bound_model(), None, None, args, 'linear')
        self.assertEqual(result['points'][0]['status'], 'invalid_sampled_map')
        self.assertEqual(result['bound'], 17.03)
        self.assertEqual(result['bound_method'], 'liplt')
        self.assertEqual(result['spectral_product_bound'], 250.)
        self.assertIsNone(result['points'][0]['efficiency'])
        self.assertEqual(result['scan_stop_reason'], 'max_inference_steps')
        self.assertNotIn('plateau_rule', result)
        self.assertEqual(result['max_inference_steps'], 100)
        self.assertEqual([p['n_steps'] for p in result['points']], [1, 5, 10, 15, 18, *range(20, 101, 5)])
        self.assertTrue(all(exploratory == (n <= 17.03) for n, exploratory in calls))
        point = result['points'][1]
        self.assertFalse(point['certified'])
        self.assertEqual(point['density_status'], 'uncertified_single_branch_estimate')
        self.assertAlmostEqual(point['efficiency']['0.001']['mean'], .75)
        self.assertEqual(point['efficiency']['0.001']['standard_error'], 0.)
        self.assertTrue(all(abs(s['ess_fraction']-.9) < 1e-6 for s in point['surveys']))

    def test_explicit_scan_settings_are_exhausted_for_flat_efficiency(self):
        args = SimpleNamespace(step_increment=5, max_inference_steps=117,
                               n_samples=4, batch_size=4, seed=0)
        with patch('flow_cert.experiment.survey', return_value=np.zeros(4)), redirect_stdout(StringIO()):
            result = scan_model(fixed_bound_model(), None, None, args, 'linear')
        self.assertEqual(result['scan_stop_reason'], 'max_inference_steps')
        self.assertEqual(result['max_inference_steps'], 117)
        self.assertEqual([p['n_steps'] for p in result['points']],
                         [1, 5, 10, 15, 18, *range(20, 116, 5), 117])

    def test_failed_certified_step_is_an_error(self):
        args = SimpleNamespace(step_increment=5, max_inference_steps=30,
                               n_samples=4, batch_size=4, seed=0)
        def fail_certified(model, params, density, n, size, batch, seed, **kwargs):
            if n == 18:
                raise InvalidResidualMap("certified failure")
            return np.zeros(4)
        with patch('flow_cert.experiment.survey', side_effect=fail_certified), redirect_stdout(StringIO()):
            with self.assertRaises(InvalidResidualMap):
                scan_model(fixed_bound_model(), None, None, args, 'linear')
