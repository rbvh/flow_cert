import itertools
import unittest
from unittest.mock import patch

import jax
import jax.numpy as jnp
import numpy as np

from flow_cert.experiment import survey
from flow_cert.flow import admissible, normal_log_prob, sample
from flow_cert.model import VelocityMLP


def spatial_params(weights):
    return {"params": {f"spatial_{i}": {"kernel": np.asarray(w, dtype=np.float32)}
                       for i, w in enumerate(weights)}}


def bounds_for(weights):
    model = VelocityMLP(num_hidden_layers=len(weights)-1)
    return model.lipschitz_bounds(spatial_params(weights))


class BoundTests(unittest.TestCase):
    def test_aligned_layers_recover_the_product_bound(self):
        for weights in (([[3., 0.], [0., 4.]], np.eye(2)), ([[2.]], [[-3.]], [[4.]])):
            bounds = bounds_for(weights)
            expected = 4. if len(weights) == 2 else 24.
            self.assertEqual(bounds["liplt"], expected)
            self.assertEqual(bounds["spectral_product"], expected)

    def test_layer_cancellation_can_improve_by_more_than_two(self):
        p = np.diag([1., 0.])
        q = np.diag([0., 1.])
        for depth in (1, 2, 5):
            weights = [p if i % 2 == 0 else q for i in range(depth+1)]
            bounds = bounds_for(weights)
            self.assertEqual(bounds["spectral_product"], 1.)
            self.assertEqual(bounds["liplt"], .5**depth)
        weights = [np.zeros((2, 3)), np.ones((3, 2))]
        self.assertEqual(bounds_for(weights)["liplt"], 0.)

    def test_recurrence_matches_independent_partition_expansion(self):
        rng = np.random.default_rng(42)
        sizes = (2, 5, 3, 4, 6, 2)
        weights = [rng.normal(size=(a, b)).astype(np.float32) for a, b in zip(sizes, sizes[1:])]
        terms = []
        # Each cut pattern groups consecutive weights before taking norms.
        # Enumerating these partitions independently checks the recurrence
        # coefficients and Flax's input-by-output matrix orientation.
        for cuts in itertools.product((False, True), repeat=len(weights)-1):
            value = 1.
            block = weights[0].astype(np.float64)
            for cut, w in zip(cuts, weights[1:]):
                if cut:
                    value *= np.linalg.norm(block, ord=2)
                    block = w.astype(np.float64)
                else:
                    block = block @ w
            terms.append(value*np.linalg.norm(block, ord=2))
        bounds = bounds_for(weights)
        np.testing.assert_allclose(bounds["liplt"], np.mean(terms), rtol=2e-6)
        self.assertLessEqual(bounds["liplt"], bounds["spectral_product"])

    def test_bound_covers_jacobians_at_different_positions_and_times(self):
        for depth in (1, 2, 5):
            model = VelocityMLP(dim=3, hidden_size=8, num_hidden_layers=depth)
            params = model.init(jax.random.PRNGKey(depth), jnp.zeros(3), 0.)
            bounds = model.lipschitz_bounds(params)
            x = jax.random.normal(jax.random.PRNGKey(depth+10), (24, 3))
            x *= jnp.tile(jnp.array([.01, 1., 20.]), 8)[:, None]
            for t in (0., .3, 1.):
                jac = jax.vmap(jax.jacfwd(lambda x: model.apply(params, x, t)))(x)
                self.assertLessEqual(float(jnp.linalg.norm(jac, ord=2, axis=(-2, -1)).max()),
                                     bounds["liplt"]*(1+2e-6))
            for name, layer in params["params"].items():
                if name.startswith("time_"):
                    layer["kernel"] *= 100
                elif "bias" in layer:
                    layer["bias"] += 100
            self.assertEqual(bounds, model.lipschitz_bounds(params))

    def test_sampling_and_surveys_use_the_tighter_frozen_bound(self):
        model = VelocityMLP(dim=2, hidden_size=2, num_hidden_layers=2)
        params = model.init(jax.random.PRNGKey(9), jnp.zeros(2), 0.)
        for i, diagonal in enumerate(([1., 0.], [0., 1.], [1., 0.])):
            params["params"][f"spatial_{i}"]["kernel"] = jnp.diag(jnp.array(diagonal))
        bounds = model.lipschitz_bounds(params)
        self.assertTrue(admissible(bounds["liplt"], 1))
        self.assertFalse(admissible(bounds["spectral_product"], 1))
        sample(model, params, jax.random.PRNGKey(10), 4, 1)
        # A survey spanning several batches computes the frozen bound once.
        with patch.object(VelocityMLP, "lipschitz_bounds", autospec=True,
                          side_effect=VelocityMLP.lipschitz_bounds) as compute, \
                patch.object(VelocityMLP, "lipschitz_bound", side_effect=AssertionError("Repeated bound calculation")):
            weights = survey(model, params, normal_log_prob, 1, 12, 4, 10)
        self.assertEqual(compute.call_count, 1)
        self.assertEqual(weights.shape, (12,))
        self.assertTrue(np.isfinite(weights).all())

    def test_unsupported_activations_fail_in_evaluation_and_certification(self):
        model = VelocityMLP(dim=2, hidden_size=4, num_hidden_layers=1)
        params = model.init(jax.random.PRNGKey(11), jnp.zeros(2), 0.)
        self.assertEqual(model.act, "tanh")
        for act in ("silu", "gelu", "unknown"):
            unsupported = VelocityMLP(dim=2, hidden_size=4, num_hidden_layers=1, act=act)
            calls = (
                lambda: unsupported.init(jax.random.PRNGKey(11), jnp.zeros(2), 0.),
                lambda: unsupported.apply(params, jnp.zeros(2), 0.),
                lambda: unsupported.apply(params, jnp.zeros(2), 0., method=unsupported.value_and_jacobian),
                lambda: unsupported.lipschitz_bounds(params),
                lambda: unsupported.lipschitz_bound(params),
            )
            for call in calls:
                with self.subTest(act=act), self.assertRaisesRegex(NotImplementedError, "Unsupported activation"):
                    call()
