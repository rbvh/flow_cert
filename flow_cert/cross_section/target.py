"""Unnormalized Z + gluons target in real-valued flow coordinates."""
import math

import jax
import jax.numpy as jnp
from jax.scipy.special import ndtr

from flow_cert.cross_section.cross_section import build_cross_section
from flow_cert.cross_section.constants import Z_MASS
from flow_cert.cross_section.phase_space import map_phase_space
from flow_cert.flow import normal_log_prob


class ZJets:
    integral_units = "pb"

    def __init__(self, n_jets=1, sqrt_s=13000.0, pt_cut=20.0, y_cut=5.0,
                 deltar_cut=0.4, chunk_size=2048):
        if not isinstance(n_jets, int) or not 0 <= n_jets <= 5:
            raise ValueError("n_jets must be an integer from 0 to 5.")
        if (not all(math.isfinite(v) and v > 0 for v in (sqrt_s, pt_cut, y_cut))
                or not math.isfinite(deltar_cut) or deltar_cut < 0
                or not isinstance(chunk_size, int) or chunk_size < 1
                or (sqrt_s / 2)**2 <= 91.1876**2 + pt_cut**2):
            raise ValueError("Invalid collision energy, cuts or physics chunk size.")
        self.n_jets, self.sqrt_s = n_jets, sqrt_s
        self.pt_cut, self.y_cut, self.deltar_cut = pt_cut, y_cut, deltar_cut
        self.chunk_size = chunk_size
        cross_section, self.dim = build_cross_section(
            n_jets=n_jets, sqrt_s=sqrt_s, pt_cut=pt_cut,
            y_cut=y_cut, deltar_cut=deltar_cut,
        )

        def cube_density(r):
            inside = jnp.all(jnp.isfinite(r) & (r > 0.0) & (r < 1.0))
            safe_r = jnp.where(inside, r, 0.5)
            return jnp.where(inside, cross_section(safe_r), 0.0)

        self._cube_density = cube_density

    def _batch(self, fn, x):
        if x.ndim != 2 or x.shape[-1] != self.dim:
            raise ValueError(f"Expected shape (n, {self.dim}), got {x.shape}.")
        if len(x) <= self.chunk_size:
            return jax.vmap(fn)(x)
        # Fixed-size chunks keep large generated matrix-element graphs bounded.
        pad = (-len(x)) % self.chunk_size
        padded = jnp.pad(x, ((0, pad), (0, 0)), constant_values=0.5)
        chunks = padded.reshape((-1, self.chunk_size, self.dim))
        _, values = jax.lax.scan(lambda _, batch: (None, jax.vmap(fn)(batch)), None, chunks)
        return values.reshape((-1,))[:len(x)]

    def cube_density(self, r):
        """d sigma / d r, including phase-space Jacobian, PDFs, flux and cuts."""
        return self._batch(self._cube_density, jnp.asarray(r, dtype=jnp.float32))

    def to_cube(self, z):
        """Real-valued flow output -> phase-space random numbers, without clipping."""
        return ndtr(jnp.asarray(z, dtype=jnp.float32))

    def momenta(self, z):
        """Incoming partons, Z, then gluons; each four-vector is (E,px,py,pz)."""
        def one(r):
            pa, pb, pv, jets, _ = map_phase_space(r, self.sqrt_s, Z_MASS, self.pt_cut, self.y_cut)
            return jnp.vstack((pa, pb, pv, jets))
        return jax.vmap(one)(self.to_cube(z))

    def log_prob(self, z):
        """log f_z(z) = log f_r(Phi(z)) + log |det D Phi(z)|."""
        z = jnp.asarray(z, dtype=jnp.float32)
        sigma = self.cube_density(self.to_cube(z))
        return jnp.where(sigma > 0.0, jnp.log(sigma), -jnp.inf) + normal_log_prob(z)

    def to_dict(self):
        return {
            "type": "z_jets", "n_jets": self.n_jets, "sqrt_s": self.sqrt_s,
            "pt_cut": self.pt_cut, "y_cut": self.y_cut, "deltar_cut": self.deltar_cut,
            "chunk_size": self.chunk_size,
        }
