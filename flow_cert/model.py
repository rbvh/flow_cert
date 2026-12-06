"""Smooth velocity network with fixed Fourier time features."""
import jax.numpy as jnp
from flax import linen as nn


class VelocityMLP(nn.Module):
    dim: int = 2
    hidden_size: int = 64
    num_hidden_layers: int = 2

    @nn.compact
    def __call__(self, x, t):
        if min(self.dim, self.hidden_size, self.num_hidden_layers) < 1:
            raise ValueError("Network dimensions must be positive.")
        t = jnp.broadcast_to(jnp.asarray(t, dtype=x.dtype), x.shape[:-1])[..., None]
        phase = 2*jnp.pi*t*jnp.array([1., 2.])
        features = jnp.concatenate((t, jnp.sin(phase), jnp.cos(phase)), axis=-1)
        for i in range(self.num_hidden_layers+1):
            width = self.hidden_size if i < self.num_hidden_layers else self.dim
            x = nn.Dense(width, dtype=jnp.float64, param_dtype=jnp.float64,
                         name=f"spatial_{i}")(x)
            x += nn.Dense(width, use_bias=False, dtype=jnp.float64, param_dtype=jnp.float64,
                          name=f"time_{i}")(features)
            if i < self.num_hidden_layers:
                x = jnp.tanh(x)
        return x
