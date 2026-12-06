from pathlib import Path
import unittest
from unittest.mock import patch

import jax
import jax.numpy as jnp
import numpy as np

from flow_cert.cross_section.constants import Z_MASS
from flow_cert.cross_section.phase_space import map_phase_space
from flow_cert.cross_section.target import ZJets
from flow_cert.cross_section.v_jets.model import madjax_patch
from flow_cert.cross_section.v_jets.processes import all_processes_jaxified as processes
from flow_cert.flow import normal_log_prob


class PhysicsTests(unittest.TestCase):
    def test_matrix_elements_pdfs_and_cuts_match_original_reference(self):
        fixture = np.load(Path(__file__).parent/'data/z_jets_reference.npz')
        for n in (0, 1, 2):
            target = ZJets(n_jets=n, chunk_size=4)
            actual = jax.jit(target.cube_density)(jnp.asarray(fixture[f'r_{n}']))
            # Compare with the original float64 reference. Forward kinematics
            # amplify float32 roundoff; keep the cut decisions exact.
            np.testing.assert_allclose(actual, fixture[f'density_{n}'], rtol=1e-3, atol=0.)
            np.testing.assert_array_equal(actual > 0, fixture[f'density_{n}'] > 0)
            self.assertEqual(actual.dtype, jnp.float32)
        self.assertEqual(float(actual[-1]), 0.)

    def test_all_retained_multiplicities_and_invalid_inputs(self):
        for n in range(6):
            self.assertTrue(callable(getattr(processes, f"smatrix_Matrix_{2*n+2}_uux_z{'g'*n}")))
        for n in (-1, 6, 1.5):
            with self.assertRaises(ValueError):
                ZJets(n_jets=n)

    def test_phase_space_conservation_and_mass_shells(self):
        for n in range(4):
            r = jax.random.uniform(jax.random.PRNGKey(n), (3*n+1,), minval=.2, maxval=.8)
            pa, pb, pv, jets, _ = map_phase_space(r, pt_cut=20., y_cut=5.)
            tolerance = 8*np.finfo(np.float32).eps
            np.testing.assert_allclose(pa+pb, pv+jets.sum(axis=0), rtol=tolerance, atol=tolerance*float(pa[0]+pb[0]))
            # E^2-|p|^2 subtracts large terms; scale roundoff by E^2.
            self.assertLessEqual(abs(float(pv[0]**2-jnp.sum(pv[1:]**2))-Z_MASS**2), tolerance*float(pv[0]**2))
            np.testing.assert_array_less(np.abs(jets[:, 0]**2-jnp.sum(jets[:, 1:]**2, axis=1)), tolerance*np.asarray(jets[:, 0]**2))

    def test_cdf_density_normalization_chunking_and_weighted_event_output(self):
        with patch('flow_cert.cross_section.target.build_cross_section', return_value=(lambda r: jnp.asarray(3.), 4)):
            target = ZJets(chunk_size=4)
        z = jax.random.normal(jax.random.PRNGKey(10), (7, 4))
        np.testing.assert_allclose(target.log_prob(z)-normal_log_prob(z), np.log(3.), atol=5e-7)
        jac = jax.jacfwd(target.to_cube)(z[0])
        np.testing.assert_allclose(jnp.linalg.slogdet(jac)[1], normal_log_prob(z[:1])[0], rtol=2e-6)
        points = jnp.full((5, 4), .5).at[0, 0].set(-.1).at[1, 0].set(1.)
        np.testing.assert_array_equal(target.cube_density(points), [0, 0, 3, 3, 3])
        momenta = target.momenta(z)
        self.assertEqual(momenta.shape, (7, 4, 4))
        np.testing.assert_allclose(momenta[:, 0]+momenta[:, 1], momenta[:, 2:].sum(axis=1), rtol=2e-6, atol=1e-4)

    def test_default_chunk_size_and_single_precision_batching(self):
        fixture = np.load(Path(__file__).parent/'data/z_jets_reference.npz')
        target = ZJets(n_jets=1)
        self.assertEqual(target.chunk_size, 2048)
        self.assertEqual(madjax_patch.complex(1., 2.).dtype, jnp.complex64)
        r = jnp.tile(jnp.asarray(fixture['r_1']), (129, 1))[:2051]
        values = jax.jit(target.cube_density)(r)
        small = jax.jit(target.cube_density)(r[:16])
        self.assertEqual(values.dtype, jnp.float32)
        # Different compiled batch shapes can change float32 fusion/roundoff.
        np.testing.assert_allclose(values, np.tile(small, 129)[:2051], rtol=1e-5)
