"""Smooth velocity network with fixed Fourier time features."""
import jax
import jax.numpy as jnp
import numpy as np
from flax import linen as nn


class VelocityMLP(nn.Module):
    dim: int = 2
    hidden_size: int = 64
    num_hidden_layers: int = 2
    act: str = "tanh"

    @nn.nowrap
    def _activation(self):
        """Function, derivative(preactivation, value), and global slope bounds."""
        if self.act == "tanh":
            return jnp.tanh, lambda _, value: 1-value*value, (0., 1.)
        raise NotImplementedError(f"Unsupported activation {self.act!r}; only 'tanh' is implemented.")

    @nn.compact
    def __call__(self, x, t, *, with_jacobian=False):
        if min(self.dim, self.hidden_size, self.num_hidden_layers) < 1:
            raise ValueError("Network dimensions must be positive.")
        activation, derivative, _ = self._activation()
        t = jnp.broadcast_to(jnp.asarray(t, dtype=x.dtype), x.shape[:-1])[..., None]
        phase = 2*jnp.pi*t*jnp.array([1., 2.])
        features = jnp.concatenate((t, jnp.sin(phase), jnp.cos(phase)), axis=-1)
        jac_t = None
        for i in range(self.num_hidden_layers+1):
            width = self.hidden_size if i < self.num_hidden_layers else self.dim
            x = nn.Dense(width, dtype=jnp.float32, param_dtype=jnp.float32,
                         name=f"spatial_{i}")(x)
            if with_jacobian:
                kernel = self.variables["params"][f"spatial_{i}"]["kernel"]
                # Carry input-by-hidden derivatives so each affine update is
                # a right matrix product, like the batched forward evaluation.
                jac_t = kernel if i == 0 else jac_t @ kernel
            x += nn.Dense(width, use_bias=False, dtype=jnp.float32, param_dtype=jnp.float32,
                          name=f"time_{i}")(features)
            if i < self.num_hidden_layers:
                preactivation = x
                x = activation(preactivation)
                if with_jacobian:
                    jac_t = jac_t * derivative(preactivation, x)[..., None, :]
        return (x, jnp.swapaxes(jac_t, -1, -2)) if with_jacobian else x

    def value_and_jacobian(self, x, t):
        """Velocity and exact chain-rule derivative J[..., output, input]."""
        return self(x, t, with_jacobian=True)

    @nn.nowrap
    def lipschitz_bounds(self, params):
        """Spectral-product and LipLT spatial bounds, uniform over time.

        Flax kernels use input-by-output order. Bound every consecutive matrix
        product, then apply Theorem 3 of Fazlyab et al. (NeurIPS 2023) using
        the activation's global slope bounds. These host calculations use
        float32, without verified rounding.
        """
        _, _, (alpha, beta) = self._activation()
        mu = np.float32(abs((alpha+beta)/2))
        rho = np.float32((beta-alpha)/2)
        activation_lip = max(abs(alpha), abs(beta))
        layers = params["params"]
        weights = [np.asarray(layers[f"spatial_{i}"]["kernel"])
                   for i in range(self.num_hidden_layers+1)]
        if any(np.asarray(w).dtype != np.float32 or not np.isfinite(w).all() for w in jax.tree.leaves(params)):
            raise ValueError("Need finite float32 model parameters.")
        norms = np.zeros((len(weights), len(weights)), dtype=np.float32)
        for first in range(len(weights)):
            product = weights[first]
            for last in range(first, len(weights)):
                if last > first:
                    product = product @ weights[last]
                if not np.isfinite(product).all():
                    raise ValueError("Nonfinite spatial matrix product.")
                norms[first, last] = np.linalg.norm(product, ord=2)
        spectral_product = (np.float32(activation_lip**self.num_hidden_layers)
                            *np.prod(np.diag(norms), dtype=np.float32))
        bounds = np.empty(len(weights), dtype=np.float32)
        bounds[0] = norms[0, 0]
        for k in range(1, len(weights)):
            bounds[k] = np.float32(mu**k)*norms[0, k]
            for j in range(k):
                bounds[k] += rho*np.float32(mu**(k-1-j))*norms[j+1, k]*bounds[j]
        if not np.isfinite(spectral_product) or not np.isfinite(bounds).all():
            raise ValueError("Nonfinite Lipschitz bound.")
        # Both are upper bounds in exact arithmetic; retain the smaller one if
        # ordinary rounding makes the LipLT result marginally larger.
        return {"liplt": float(min(bounds[-1], spectral_product)),
                "spectral_product": float(spectral_product)}

    @nn.nowrap
    def lipschitz_bound(self, params):
        """Default spatial bound for this model: LipLT."""
        return self.lipschitz_bounds(params)["liplt"]
