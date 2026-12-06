"""The two supported conditional flow-matching paths."""
import jax.numpy as jnp


def coefficients(t, path):
    if path == "linear":
        return 1-t, t, -jnp.ones_like(t), jnp.ones_like(t)
    if path == "sincos":
        angle = jnp.pi*t/2
        alpha, beta = jnp.cos(angle), jnp.sin(angle)
        return alpha, beta, -jnp.pi*beta/2, jnp.pi*alpha/2
    raise ValueError("Path must be linear or sincos.")
