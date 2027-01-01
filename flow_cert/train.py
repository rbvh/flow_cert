"""Streaming importance-weighted FM; every target point is evaluated once."""
import math
import time

import jax
import jax.numpy as jnp
import numpy as np
import optax

from flow_cert.flow import normal_log_prob, sample, step_anchor
from flow_cert.paths import coefficients


def loss(model, params, x0, x1, t, weights, path):
    alpha, beta, da, db = coefficients(t, path)
    x = alpha[:, None]*x0+beta[:, None]*x1
    velocity = da[:, None]*x0+db[:, None]*x1
    error = jnp.sum((model.apply(params, x, t)-velocity)**2, axis=-1)
    return jnp.mean(jax.lax.stop_gradient(weights)*error)


def draw_batch(model, proposal, target, rng, n):
    if proposal is None:
        x = jax.random.normal(rng, (n, model.dim), dtype=jnp.float32)
        log_q = normal_log_prob(x)
    else:
        params, n_steps, bound = proposal
        x, log_q = sample(model, params, rng, n, n_steps, bound=bound)
    log_weights = target(x)-log_q
    values = np.asarray(log_weights)
    if np.isnan(values).any() or np.isposinf(values).any():
        raise RuntimeError("Invalid target/proposal weight.")
    return jax.lax.stop_gradient(x), jax.lax.stop_gradient(log_weights)


def train(model, params, target, rng, path="linear", batch_size=512,
          learning_rate=1e-3, max_updates=10000, status_fn=print):
    """Refresh the frozen proposal/check stopping every 100 updates.

    A discarded Gaussian pilot fixes the weight scale. Every subsequent batch
    is independent; normalization never uses the current training minibatch.
    Five checks without a 0.1% relative improvement stop training. Restore the
    best window's end parameters; a maximum update budget bounds noisy runs.
    """
    coefficients(jnp.asarray(.5), path)
    if batch_size < 1 or max_updates < 1 or not math.isfinite(learning_rate) or learning_rate <= 0:
        raise ValueError("Need positive batch size, update budget and learning rate.")
    density = jax.jit(target.log_prob)
    optimizer = optax.adamw(learning_rate, weight_decay=1e-4)
    state = optimizer.init(params)
    started = time.perf_counter()
    initial_bounds = model.lipschitz_bounds(params)
    if status_fn is not None:
        status_fn(f"Initial | B(LipLT) {initial_bounds['liplt']:.3f} | B(product) {initial_bounds['spectral_product']:.3f}")
    n_evaluations = 0
    for _ in range(100):
        rng, key = jax.random.split(rng)
        _, log_w = draw_batch(model, None, density, key, batch_size)
        n_evaluations += batch_size
        if bool(jnp.any(jnp.isfinite(log_w))):
            log_scale = float(jax.scipy.special.logsumexp(log_w)-jnp.log(batch_size))
            break
    else:
        raise RuntimeError("No nonzero target weights in the Gaussian pilot; check cuts/proposal coverage.")

    @jax.jit
    def update(params, state, x1, log_w, key):
        k0, kt = jax.random.split(key)
        x0 = jax.random.normal(k0, x1.shape, dtype=jnp.float32)
        t = jax.random.uniform(kt, (len(x1),), dtype=jnp.float32)
        weights = jnp.exp(log_w-log_scale)
        value, gradient = jax.value_and_grad(lambda p: loss(model, p, x0, x1, t, weights, path))(params)
        updates, state = optimizer.update(gradient, state, params)
        return optax.apply_updates(params, updates), state, value

    proposal = None
    best_params, best_loss, significant_best = params, math.inf, math.inf
    best_update, stale = 0, 0
    window_loss, window_positive = [], 0
    history = []
    stop_reason = "max_updates"
    for step in range(1, max_updates+1):
        rng, kdata, ktrain = jax.random.split(rng, 3)
        x1, log_w = draw_batch(model, proposal, density, kdata, batch_size)
        n_evaluations += batch_size
        params, state, value = update(params, state, x1, log_w, ktrain)
        value = float(value)
        if not math.isfinite(value):
            raise RuntimeError("Nonfinite training loss; inspect importance-weight variance.")
        window_loss.append(value)
        window_positive += int(jnp.sum(jnp.isfinite(log_w)))
        if step % 100 and step != max_updates:
            continue
        mean_loss = float(np.mean(window_loss))
        bounds = model.lipschitz_bounds(params)
        bound = bounds["liplt"]
        n_steps = step_anchor(bound)
        history.append({"update": step, "loss": mean_loss, "bound": bound,
                        "spectral_product_bound": bounds["spectral_product"],
                        "proposal_steps": n_steps, "positive_targets": window_positive})
        if window_positive:
            if mean_loss < best_loss:
                best_params, best_loss, best_update = params, mean_loss, step
            if math.isinf(significant_best) or mean_loss < significant_best*(1-1e-3):
                significant_best, stale = mean_loss, 0
            else:
                stale += 1
        if status_fn is not None:
            status_fn(f"Update {step:6d} | loss {mean_loss:.6g} | B(LipLT) {bound:.3f} | B(product) {bounds['spectral_product']:.3f} | proposal steps {n_steps}")
        if stale >= 5:
            stop_reason = "loss_plateau"
            break
        proposal = (params, n_steps, bound)
        window_loss, window_positive = [], 0
    if not best_update:
        raise RuntimeError("No usable weighted training window.")
    return best_params, {"history": history, "updates": step, "best_update": best_update,
                         "initial_bounds": initial_bounds,
                         "stop_reason": stop_reason, "target_evaluations": n_evaluations,
                         "log_weight_scale": log_scale, "seconds": time.perf_counter()-started}
