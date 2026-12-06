"""Forward residual maps and their discrete change-of-variables densities."""
from functools import partial
import math

import jax
import jax.numpy as jnp
import numpy as np


def normal_log_prob(x):
    return -.5*(jnp.sum(x*x, axis=-1)+x.shape[-1]*jnp.log(2*jnp.pi))


def lipschitz_bound(params):
    """Product of spatial spectral norms; float64 SVD, without verified rounding."""
    layers = params["params"]
    weights = [layers[f"spatial_{i}"]["kernel"] for i in range(sum(k.startswith("spatial_") for k in layers))]
    if not weights or any(np.asarray(w).dtype != np.float64 or not np.isfinite(w).all() for w in jax.tree.leaves(params)):
        raise ValueError("Need finite float64 model parameters.")
    bound = math.prod(float(np.linalg.norm(w, ord=2)) for w in weights)
    if not math.isfinite(bound):
        raise ValueError("Nonfinite Lipschitz bound.")
    return bound


def admissible(bound, n_steps):
    if not math.isfinite(bound) or bound < 0 or not isinstance(n_steps, int) or n_steps < 1:
        return False
    return bool(np.max(np.diff(np.linspace(0., 1., n_steps+1)))*bound < 1.)


def minimum_steps(bound):
    if not math.isfinite(bound) or bound < 0:
        raise ValueError("Need a finite nonnegative bound.")
    n = max(1, math.floor(bound)+1)
    while not admissible(bound, n):
        n += 1
    return n


def step_counts(bound):
    """First certified count, then a rounded anchor and multiples up to 8x."""
    first = minimum_steps(bound)
    quantum = 5 if first < 50 else 10
    anchor = quantum*math.ceil(first/quantum)
    counts = sorted({first, *[max(first, quantum*math.ceil(anchor*factor/quantum))
                              for factor in (1., 1.25, 1.5, 2., 3., 4., 6., 8.)]})
    return anchor, counts


@partial(jax.jit, static_argnames=("model", "n_steps"))
def transform(model, params, z, n_steps):
    """Pure kernel. The public sampler checks the bound before execution."""
    times = jnp.asarray(np.linspace(0., 1., n_steps+1))

    def step(state, interval):
        x, log_q, valid = state
        s, t = interval
        h = t-s
        jac = jax.vmap(jax.jacfwd(lambda x: model.apply(params, x, s)))(x)
        sign, logdet = jnp.linalg.slogdet(jnp.eye(model.dim)+h*jac)
        y = x+h*model.apply(params, x, s)
        valid &= jnp.all(sign > 0) & jnp.all(jnp.isfinite(logdet)) & jnp.all(jnp.isfinite(y))
        return (y, log_q-logdet, valid), None

    result, _ = jax.lax.scan(step, (z, normal_log_prob(z), True), (times[:-1], times[1:]))
    return result


def sample(model, params, rng, n, n_steps):
    bound = lipschitz_bound(params)
    if not admissible(bound, n_steps):
        raise ValueError(f"Uncertified step count: need N > B={bound:.6g}.")
    if n < 1:
        raise ValueError("Sample size must be positive.")
    z = jax.random.normal(rng, (n, model.dim), dtype=jnp.float64)
    x, log_q, valid = transform(model, params, z, n_steps)
    if not bool(valid):
        raise RuntimeError("Nonpositive determinant or nonfinite residual map.")
    return x, log_q
