"""Smooth velocity network with fixed Fourier time features."""
import jax.numpy as jnp
from flax import linen as nn


class VelocityMLP(nn.Module):
    dim: int = 2
    hidden_size: int = 64
    num_hidden_layers: int = 2

    @nn.compact
    def __call__(self, x, t, *, with_jacobian=False):
        if min(self.dim, self.hidden_size, self.num_hidden_layers) < 1:
            raise ValueError("Network dimensions must be positive.")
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
                x = jnp.tanh(x)
                if with_jacobian:
                    jac_t = jac_t * (1-x*x)[..., None, :]
        return (x, jnp.swapaxes(jac_t, -1, -2)) if with_jacobian else x

    def value_and_jacobian(self, x, t):
        """Velocity and exact tanh-chain-rule derivative J[..., output, input]."""
        return self(x, t, with_jacobian=True)
