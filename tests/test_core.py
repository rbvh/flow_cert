import math
import unittest
from unittest.mock import patch

from flax import linen as nn
import jax
import jax.numpy as jnp
import numpy as np

from flow_cert.experiment import importance_statistics
from flow_cert.flow import InvalidResidualMap, admissible, minimum_steps, normal_log_prob, sample, scan_increment, step_counts, transform
from flow_cert.model import VelocityMLP
from flow_cert.paths import coefficients
from flow_cert.targets import Gaussian, TOY_NAMES, toy_target
from flow_cert.train import draw_batch, loss, train


class Affine(nn.Module):
    dim: int = 2

    @nn.compact
    def __call__(self, x, t):
        return nn.Dense(self.dim, name="spatial_0", dtype=jnp.float32, param_dtype=jnp.float32)(x)

    def lipschitz_bound(self, params):
        return float(np.linalg.norm(params["params"]["spatial_0"]["kernel"], ord=2))


class CoreTests(unittest.TestCase):
    def test_adaptive_counts_and_strict_boundary(self):
        self.assertFalse(admissible(10., 10))
        self.assertEqual(minimum_steps(10.), 11)
        for bound in (0., .1, 4.9, 10., 49.5, 58.2, 101.3):
            anchor, counts = step_counts(bound)
            first = minimum_steps(bound)
            self.assertGreater(first, bound)
            self.assertEqual(first, minimum_steps(bound))
            self.assertEqual(anchor % (5 if first < 50 else 10), 0)
            self.assertEqual(counts[0], 1)
            self.assertIn(first, counts)
            increment = scan_increment(anchor)
            self.assertEqual(counts[-1], 5*increment*max(1, math.ceil(bound/increment)))
            self.assertTrue(any(admissible(bound, n) for n in counts))
            if bound >= 1:
                self.assertTrue(any(not admissible(bound, n) for n in counts))
        self.assertEqual(step_counts(17.03, increment=5, max_steps=30)[1], [1, 5, 10, 15, 18, 20, 25, 30])
        self.assertEqual(step_counts(17.03, increment=5)[1][-1], 100)
        self.assertEqual(step_counts(20., increment=5)[1][-1], 100)
        self.assertEqual(step_counts(17.03, increment=10)[1][-1], 100)
        self.assertEqual(step_counts(0., increment=5)[1][-1], 25)
        with self.assertRaises(ValueError):
            minimum_steps(math.inf)

    def test_path_endpoints_and_derivatives(self):
        for path in ("linear", "sincos"):
            a, b, _, _ = coefficients(jnp.array([0., 1.]), path)
            np.testing.assert_allclose(a, [1, 0], atol=1e-7)
            np.testing.assert_allclose(b, [0, 1], atol=1e-7)
            for t in (.1, .5, .9):
                _, _, da, db = coefficients(t, path)
                actual = jax.jacfwd(lambda t: jnp.array(coefficients(t, path)[:2]))(t)
                np.testing.assert_allclose(actual, [da, db], rtol=2e-6, atol=1e-7)

    def test_discrete_density_and_analytic_inverse(self):
        model = Affine()
        matrix = np.array([[.3, .1], [-.2, .25]])
        bias = np.array([.2, -.3])
        params = {"params": {"spatial_0": {"kernel": jnp.asarray(matrix.T), "bias": jnp.asarray(bias)}}}
        z = jax.random.normal(jax.random.PRNGKey(1), (128, 2))
        for n_steps in (7, 16):
            x, log_q, valid = transform(model, params, z, n_steps)
            total, shift = np.eye(2), np.zeros(2)
            h = float(np.float32(1./n_steps))
            for _ in range(n_steps):
                update = np.eye(2)+h*matrix
                total, shift = update@total, update@shift+h*bias
            recovered = np.linalg.solve(total, (np.asarray(x)-shift).T).T
            expected = normal_log_prob(jnp.asarray(recovered))-np.linalg.slogdet(total)[1]
            self.assertTrue(bool(valid))
            np.testing.assert_allclose(recovered, z, rtol=2e-6, atol=2e-6)
            np.testing.assert_allclose(log_q, expected, rtol=2e-6, atol=5e-6)
            np.testing.assert_allclose(x, np.asarray(z)@total.T+shift, rtol=2e-6, atol=2e-6)
            self.assertEqual(x.dtype, jnp.float32)
            self.assertEqual(log_q.dtype, jnp.float32)
        bad = {"params": {"spatial_0": {"kernel": jnp.eye(2)*2, "bias": jnp.zeros(2)}}}
        with self.assertRaises(ValueError):
            sample(model, bad, jax.random.PRNGKey(2), 4, 1)
        # A noncontractive affine map can still be invertible. Exploration is
        # explicitly opt-in and does not change the default admission rule.
        x, log_q = sample(model, bad, jax.random.PRNGKey(2), 4, 1, allow_uncertified=True)
        self.assertTrue(bool(jnp.isfinite(log_q).all()))
        singular = {"params": {"spatial_0": {"kernel": -jnp.eye(2), "bias": jnp.zeros(2)}}}
        with self.assertRaises(InvalidResidualMap):
            sample(model, singular, jax.random.PRNGKey(2), 4, 1, allow_uncertified=True)

    def test_network_bound_ignores_time_only_weights(self):
        model = VelocityMLP(hidden_size=8)
        params = model.init(jax.random.PRNGKey(3), jnp.zeros(2), 0.)
        self.assertFalse(jax.config.x64_enabled)
        self.assertTrue(all(w.dtype == jnp.float32 for w in jax.tree.leaves(params)))
        bound = model.lipschitz_bound(params)
        for name in params["params"]:
            if name.startswith("time_"):
                params["params"][name]["kernel"] *= 100
        self.assertEqual(bound, model.lipschitz_bound(params))
        x = jax.random.normal(jax.random.PRNGKey(4), (64, 2))
        for t in (0., .4, 1.):
            jac = jax.vmap(jax.jacfwd(lambda x: model.apply(params, x, t)))(x)
            self.assertLessEqual(float(jnp.linalg.norm(jac, ord=2, axis=(-2, -1)).max()), bound*(1+2e-6))

    def test_analytic_jacobian_matches_autodiff(self):
        for dim, width, depth in ((1, 8, 1), (2, 8, 2), (7, 12, 3), (20, 32, 2)):
            with self.subTest(dim=dim, depth=depth):
                model = VelocityMLP(dim=dim, hidden_size=width, num_hidden_layers=depth)
                params = model.init(jax.random.PRNGKey(dim), jnp.zeros(dim), 0.)
                x = jax.random.normal(jax.random.PRNGKey(dim+30), (18, dim))
                x *= jnp.tile(jnp.array([.01, 1., 20.]), 6)[:, None]
                t = jnp.linspace(0., 1., len(x))
                value, jac = jax.jit(lambda x, t: model.apply(
                    params, x, t, method=model.value_and_jacobian))(x, t)
                expected = jax.jit(jax.vmap(jax.jacfwd(
                    lambda x, t: model.apply(params, x, t), argnums=0)))(x, t)
                np.testing.assert_allclose(value, model.apply(params, x, t), rtol=2e-6, atol=2e-6)
                np.testing.assert_allclose(jac, expected, rtol=3e-5, atol=3e-6)
                self.assertEqual(jac.shape, (len(x), dim, dim))
                self.assertEqual(jac.dtype, jnp.float32)
                single_value, single_jac = model.apply(
                    params, x[0], t[0], method=model.value_and_jacobian)
                np.testing.assert_allclose(single_value, value[0], rtol=2e-6, atol=2e-6)
                np.testing.assert_allclose(single_jac, expected[0], rtol=3e-5, atol=3e-6)

    def test_analytic_flow_matches_autodiff_density(self):
        for dim in (2, 7, 20):
            model = VelocityMLP(dim=dim, hidden_size=16)
            params = model.init(jax.random.PRNGKey(dim), jnp.zeros(dim), 0.)
            z = jax.random.normal(jax.random.PRNGKey(dim+30), (8, dim))
            for n_steps in (12, 50):
                h = np.float32(1./n_steps)
                def reference(z):
                    def step(k, state):
                        x, log_q = state
                        jac = jax.vmap(jax.jacfwd(lambda point: model.apply(params, point, k*h)))(x)
                        _, logdet = jnp.linalg.slogdet(jnp.eye(dim)+h*jac)
                        return x+h*model.apply(params, x, k*h), log_q-logdet
                    return jax.lax.fori_loop(0, n_steps, step, (z, normal_log_prob(z)))
                expected_x, expected_log_q = jax.jit(reference)(z)
                x, log_q, valid = transform(model, params, z, n_steps)
                self.assertTrue(bool(valid))
                np.testing.assert_allclose(x, expected_x, rtol=3e-6, atol=3e-6)
                np.testing.assert_allclose(log_q, expected_log_q, rtol=3e-6, atol=1e-5)

    def test_importance_weighted_loss_has_target_gradient(self):
        model = Affine(dim=1)
        params = {"params": {"spatial_0": {"kernel": jnp.zeros((1, 1)), "bias": jnp.array([.3])}}}
        x1 = jnp.array([[0.], [0.], [0.], [2.]])
        weights = jnp.array([2/3]*3+[2.])
        x0, t = jnp.zeros_like(x1), jnp.ones(4)*.5
        value, grad = jax.value_and_grad(lambda p: loss(model, p, x0, x1, t, weights, "linear"))(params)
        self.assertAlmostEqual(float(value), .5*(.3**2+(.3-2)**2))
        self.assertAlmostEqual(float(grad['params']['spatial_0']['bias'][0]), 2*(.3-1), places=6)
        np.testing.assert_array_equal(jax.grad(lambda w: loss(model, params, x0, x1, t, w, "linear"))(weights), jnp.zeros(4))

    def test_streaming_refresh_and_fresh_data(self):
        class DensityOnly:
            dim = 2
            log_prob = staticmethod(normal_log_prob)
            def sample(self, *args):
                raise AssertionError("Training must only evaluate the target density.")
        model = VelocityMLP(hidden_size=4, num_hidden_layers=1)
        params = model.init(jax.random.PRNGKey(5), jnp.zeros(2), 0.)
        proposals, keys = [], []
        def draw(*args):
            proposals.append(args[1]); keys.append(np.asarray(args[3]).tobytes())
            return draw_batch(*args)
        with patch('flow_cert.train.draw_batch', side_effect=draw):
            params, info = train(model, params, DensityOnly(), jax.random.PRNGKey(6),
                                 batch_size=16, max_updates=101, status_fn=None)
        self.assertEqual(len(keys), len(set(keys)))
        self.assertTrue(all(p is None for p in proposals[:101]))
        self.assertIsNotNone(proposals[101])
        self.assertEqual(info['target_evaluations'], 102*16)
        self.assertEqual(info['updates'], 101)
        self.assertEqual(info['stop_reason'], 'max_updates')
        self.assertTrue(math.isfinite(model.lipschitz_bound(params)))
        self.assertTrue(all(w.dtype == jnp.float32 for w in jax.tree.leaves(params)))

    def test_plateau_stops_and_restores_best_window(self):
        model = VelocityMLP(hidden_size=4, num_hidden_layers=1)
        params = model.init(jax.random.PRNGKey(7), jnp.zeros(2), 0.)
        snapshots = []
        original_bounds = VelocityMLP.lipschitz_bounds
        def capture_bound(model, current):
            snapshots.append(jax.tree.map(np.asarray, current))
            return original_bounds(model, current)
        with patch('flow_cert.train.draw_batch', return_value=(jnp.zeros((2, 2)), jnp.zeros(2))), \
                patch('flow_cert.train.loss', return_value=jnp.asarray(1.)), \
                patch.object(VelocityMLP, 'lipschitz_bounds', autospec=True, side_effect=capture_bound):
            fitted, info = train(model, params, Gaussian(), jax.random.PRNGKey(8), batch_size=2,
                            max_updates=1000, status_fn=None)
        self.assertEqual(info['updates'], 600)
        self.assertEqual(info['best_update'], 100)
        self.assertEqual(info['stop_reason'], 'loss_plateau')
        # Snapshot zero is the initialized network; one is the best window.
        for best, restored in zip(jax.tree.leaves(snapshots[1]), jax.tree.leaves(fitted)):
            np.testing.assert_array_equal(restored, best)

    def test_efficiency_includes_rejected_trials_and_is_scale_invariant(self):
        weights = np.array([100.]+[1.]*900+[0.]*99)
        with np.errstate(divide='ignore'):
            lw = np.log(weights)
        stats = importance_statistics(lw)
        self.assertAlmostEqual(stats['epsilon']['0.0'], .01)
        self.assertAlmostEqual(stats['epsilon']['0.001'], .01)
        self.assertAlmostEqual(stats['positive_fraction'], .901)
        for tail, value in stats['epsilon'].items():
            self.assertAlmostEqual(importance_statistics(lw+1000)['epsilon'][tail], value)
        self.assertEqual(importance_statistics(np.full(8, -np.inf))['epsilon']['0.0'], 0.)

    def test_toy_densities_and_batched_samplers(self):
        for name in TOY_NAMES:
            target = toy_target(name)
            x = target.sample(jax.random.PRNGKey(9), 128)
            self.assertEqual(x.shape, (128, 2))
            self.assertTrue(bool(jnp.isfinite(target.log_prob(x)).all()))
