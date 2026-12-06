from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from flax import linen as nn
import jax.numpy as jnp
import numpy as np

from flow_cert.experiment import TAILS, plateau_reached, scan_model
from flow_cert.flow import InvalidResidualMap, admissible, lipschitz_bound, transform
from flow_cert.targets import Gaussian


def point(n, values=(.5, .5, .5), certified=True):
    return {"n_steps": n, "certified": certified, "status": "ok",
            "surveys": [{"epsilon": {str(t): v for t in TAILS}} for v in values]}


class Folded(nn.Module):
    dim: int = 1

    @nn.compact
    def __call__(self, x, t):
        x = nn.Dense(1, use_bias=False, name="spatial_0", dtype=jnp.float32, param_dtype=jnp.float32)(x)
        return nn.Dense(1, use_bias=False, name="spatial_1", dtype=jnp.float32, param_dtype=jnp.float32)(jnp.tanh(x))


class ScanTests(unittest.TestCase):
    def test_flat_curve_passes_but_short_or_uncertified_windows_do_not(self):
        points = [point(n, (.4, .5, .6)) for n in range(10, 85, 5)]
        self.assertTrue(plateau_reached(points, 20))
        self.assertFalse(plateau_reached(points[:-1], 20))
        self.assertFalse(plateau_reached([point(n, certified=False) for n in range(5, 85, 5)], 20))
        self.assertFalse(plateau_reached([point(n, (0., 0., 0.)) for n in range(10, 85, 5)], 20))

    def test_small_adjacent_changes_do_not_hide_drift_over_a_doubling(self):
        points = [point(n, (0.6-1/n,)*3) for n in range(10, 85, 5)]
        self.assertLess(abs((.6-1/80)-(.6-1/75)), .005)
        self.assertFalse(plateau_reached(points, 20))

    def test_paired_uncertainty_and_nonmonotonic_changes_prevent_stopping(self):
        points = [point(n) for n in range(10, 85, 5)]
        points[-1] = point(80, (.49, .5, .51))
        self.assertFalse(plateau_reached(points, 20))
        points[-1] = point(80)
        points[-3] = point(70, (.51,)*3)
        self.assertFalse(plateau_reached(points, 20))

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
        self.assertFalse(admissible(lipschitz_bound(params), 1))
        np.testing.assert_allclose(y, 0., atol=5e-7)  # Distinct inputs, same output.
        true_q_at_zero = 1/np.sqrt(2*np.pi)+2*np.exp(-root**2/2)/(np.sqrt(2*np.pi)*abs(1-2/np.cosh(root)**2))
        self.assertGreater(true_q_at_zero, float(jnp.exp(branch_log_q[0])))

    def test_scan_marks_failed_and_uncertified_points_and_stops_at_plateau(self):
        args = SimpleNamespace(step_increment=5, max_inference_steps=None,
                               n_samples=4, batch_size=4, seed=0)
        calls = []

        def fake_survey(model, params, density, n, size, batch, seed, *, allow_uncertified):
            calls.append((n, allow_uncertified))
            if n == 1:
                raise InvalidResidualMap("test failure")
            return np.full((size, 2), n), np.zeros(size), np.log(np.array([1., 2., 1., 2.]))

        with tempfile.TemporaryDirectory() as tmp:
            with patch('flow_cert.experiment.lipschitz_bound', return_value=17.03), \
                    patch('flow_cert.experiment.survey', side_effect=fake_survey), \
                    patch('flow_cert.experiment.save_events') as save, redirect_stdout(StringIO()):
                result = scan_model(None, None, Gaussian(), None, args, Path(tmp), 'linear')
            self.assertEqual(result['points'][0]['status'], 'invalid_sampled_map')
            self.assertIsNone(result['points'][0]['efficiency'])
            self.assertEqual(result['scan_stop_reason'], 'efficiency_plateau')
            self.assertEqual(result['max_inference_steps'], 100)
            self.assertEqual(result['points'][-1]['n_steps'], 90)
            self.assertEqual(result['sample_steps'], 90)
            self.assertTrue(all(exploratory == (n <= 17.03) for n, exploratory in calls))
            np.testing.assert_array_equal(save.call_args.args[2], np.full((4, 2), 90))
            self.assertFalse((Path(tmp)/'weights_1.npz').exists())
            with np.load(Path(tmp)/'weights_5.npz') as data:
                signature = json.loads(str(data['signature']))
                self.assertFalse(signature['certified'])
                self.assertEqual(signature['density_status'], 'uncertified_single_branch_estimate')

    def test_scan_cap_is_reported_without_claiming_a_plateau(self):
        args = SimpleNamespace(step_increment=5, max_inference_steps=30,
                               n_samples=4, batch_size=4, seed=0)
        with tempfile.TemporaryDirectory() as tmp, \
                patch('flow_cert.experiment.lipschitz_bound', return_value=17.03), \
                patch('flow_cert.experiment.survey', return_value=(np.zeros((4, 2)), np.zeros(4), np.zeros(4))), \
                patch('flow_cert.experiment.save_events'), redirect_stdout(StringIO()):
            result = scan_model(None, None, Gaussian(), None, args, Path(tmp), 'linear')
        self.assertEqual(result['scan_stop_reason'], 'max_inference_steps')
        self.assertEqual(result['points'][-1]['n_steps'], 30)

    def test_failed_certified_step_is_an_error(self):
        args = SimpleNamespace(step_increment=5, max_inference_steps=30,
                               n_samples=4, batch_size=4, seed=0)
        def fail_certified(model, params, density, n, size, batch, seed, **kwargs):
            if n == 18:
                raise InvalidResidualMap("certified failure")
            return np.zeros((4, 2)), np.zeros(4), np.zeros(4)
        with tempfile.TemporaryDirectory() as tmp, \
                patch('flow_cert.experiment.lipschitz_bound', return_value=17.03), \
                patch('flow_cert.experiment.survey', side_effect=fail_certified), redirect_stdout(StringIO()):
            with self.assertRaises(InvalidResidualMap):
                scan_model(None, None, Gaussian(), None, args, Path(tmp), 'linear')
