"""Forward residual maps and their discrete change-of-variables densities."""
from functools import partial
import math

import jax
import jax.numpy as jnp
import numpy as np


def normal_log_prob(x):
    return -.5*(jnp.sum(x*x, axis=-1)+x.shape[-1]*jnp.log(2*jnp.pi))


def lipschitz_bound(params):
    """Product of spatial spectral norms; float32 SVD, without verified rounding."""
    layers = params["params"]
    weights = [layers[f"spatial_{i}"]["kernel"] for i in range(sum(k.startswith("spatial_") for k in layers))]
    if not weights or any(np.asarray(w).dtype != np.float32 or not np.isfinite(w).all() for w in jax.tree.leaves(params)):
        raise ValueError("Need finite float32 model parameters.")
    norms = np.array([np.linalg.norm(w, ord=2) for w in weights], dtype=np.float32)
    bound = float(np.prod(norms, dtype=np.float32))
    if not math.isfinite(bound):
        raise ValueError("Nonfinite Lipschitz bound.")
    return bound


def admissible(bound, n_steps):
    if not math.isfinite(bound) or bound < 0 or not isinstance(n_steps, int) or n_steps < 1:
        return False
    return bool(np.float32(1./n_steps)*np.float32(bound) < np.float32(1.))


def minimum_steps(bound):
    if not math.isfinite(bound) or bound < 0:
        raise ValueError("Need a finite nonnegative bound.")
    n = max(1, math.floor(bound)+1)
    while not admissible(bound, n):
        n += 1
    return n


def step_anchor(bound):
    first = minimum_steps(bound)
    quantum = 5 if first < 50 else 10
    return quantum*math.ceil(first/quantum)


def scan_increment(anchor):
    """Round roughly a quarter of the anchor to a simple 1/2/5 increment."""
    target = max(1., anchor/4)
    scale = 10**math.floor(math.log10(target))
    return int(next(factor for factor in (1, 2, 5, 10) if factor*scale >= target)*scale)


def step_counts(bound, increment=None, max_steps=None):
    """Fixed increments, including N=1 and the first certified count."""
    anchor = step_anchor(bound)
    increment = scan_increment(anchor) if increment is None else increment
    if not isinstance(increment, int) or increment < 1:
        raise ValueError("Scan increment must be a positive integer.")
    if max_steps is None:
        rounded_bound = increment*max(1, math.ceil(bound/increment))
        max_steps = 5*rounded_bound
    if not isinstance(max_steps, int) or max_steps < 1:
        raise ValueError("Scan increment and maximum step count must be positive integers.")
    first = minimum_steps(bound)
    counts = sorted({1, max_steps, *range(increment, max_steps+1, increment),
                     *([first] if first <= max_steps else [])})
    return anchor, counts


@partial(jax.jit, static_argnames=("model",))
def _transform(model, params, z, n_steps, h):
    # A dynamic loop bound lets different inference counts share compilation.
    def step(k, state):
        x, log_q, valid = state
        s = k*h
        if hasattr(model, "value_and_jacobian"):
            velocity, jac = model.apply(params, x, s, method=model.value_and_jacobian)
        else:
            # Retain support for other smooth modules without an analytic rule.
            jac = jax.vmap(jax.jacfwd(lambda x: model.apply(params, x, s)))(x)
            velocity = model.apply(params, x, s)
        sign, logdet = jnp.linalg.slogdet(jnp.eye(model.dim)+h*jac)
        y = x+h*velocity
        valid &= jnp.all(sign > 0) & jnp.all(jnp.isfinite(logdet)) & jnp.all(jnp.isfinite(y))
        return y, log_q-logdet, valid

    return jax.lax.fori_loop(0, n_steps, step, (z, normal_log_prob(z), True))


def transform(model, params, z, n_steps):
    """Pure forward map; use the same float32 h as the admission check."""
    if not isinstance(n_steps, int) or n_steps < 1:
        raise ValueError("Step count must be a positive integer.")
    return _transform(model, params, z, n_steps, np.float32(1./n_steps))


class InvalidResidualMap(RuntimeError):
    """A sampled residual update failed its sign/finiteness checks."""


def sample(model, params, rng, n, n_steps, *, allow_uncertified=False):
    """Forward samples and determinant expressions.

    With allow_uncertified=True, the returned expression is only a single-
    branch heuristic: positive sampled determinants do not prove injectivity.
    Training always uses the certified default.
    """
    bound = lipschitz_bound(params)
    if not isinstance(n_steps, int) or n_steps < 1:
        raise ValueError("Step count must be a positive integer.")
    if not allow_uncertified and not admissible(bound, n_steps):
        raise ValueError(f"Uncertified step count: need N > B={bound:.6g}.")
    if n < 1:
        raise ValueError("Sample size must be positive.")
    z = jax.random.normal(rng, (n, model.dim), dtype=jnp.float32)
    x, log_q, valid = transform(model, params, z, n_steps)
    if not bool(valid):
        raise InvalidResidualMap("Nonpositive determinant or nonfinite residual map on sampled points.")
    return x, log_q
