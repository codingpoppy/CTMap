"""Multinomial mixtures with component-size scaling and optional Hill or Shannon regularization."""

from __future__ import annotations
import jax
import jax.numpy as jnp
import numpy as np
import optax
from jax.nn import softmax


def effective_counts(data, gamma):
    """Each appearance in an overlapping neighborhood contributes once."""
    return (gamma * data.sum(axis=1, keepdims=True)).sum(axis=0)


def positive_median(counts):
    return float(np.median(counts[counts > 0]))


def _update(data, gamma, theta, alpha, floor, steps, eps, regularization):
    totals = effective_counts(data, gamma)
    weights = jnp.asarray(totals / positive_median(totals))
    data = jnp.asarray(data)
    gamma = jnp.asarray(gamma)

    def loss(logits):
        profiles = softmax(logits, axis=0)
        profiles = profiles / jnp.sum(profiles, axis=0, keepdims=True)
        log_profiles = jnp.log(profiles + eps)
        q = jnp.sum(gamma * (data @ log_profiles))
        if alpha == 0.0 or regularization == "none":
            return -q
        if regularization == "hill_floor":
            diversity = 1.0 / jnp.sum(profiles**2, axis=0)
        elif regularization in ("entropy", "entropy_floor"):
            entropy = -jnp.sum(profiles * log_profiles, axis=0)
            if regularization == "entropy":
                return -(q + alpha * jnp.sum(weights * entropy))
            # Normalize only for the thresholded Shannon penalty.
            denom = jnp.maximum(jnp.log(float(max(profiles.shape[0], 2))), eps)
            diversity = entropy / denom
        else:
            raise ValueError(f"Unknown regularization mode {regularization!r}")
        shortfall = jnp.square(jnp.maximum(floor - diversity, 0.0))
        return -(q - alpha * jnp.sum(weights * shortfall))

    params = jnp.log(jnp.asarray(theta) + eps)
    optimizer = optax.adam(0.01)
    state = optimizer.init(params)

    @jax.jit
    def step(params, state):
        value, grads = jax.value_and_grad(loss)(params)
        updates, state = optimizer.update(grads, state)
        return optax.apply_updates(params, updates), state, value

    previous = float("inf")
    stable = 0
    for _ in range(steps):
        params, state, value = step(params, state)
        current = float(value)
        stable = stable + 1 if abs(previous - current) < 1e-5 else 0
        if stable >= 5:
            break
        previous = current
    theta = np.asarray(softmax(params, axis=0))
    theta = np.clip(theta, eps, None)
    return theta / theta.sum(axis=0, keepdims=True)


def _em(data, n_components, seed, alpha, floor, limit, steps, regularization):
    eps = 1e-12
    rng = np.random.RandomState(seed)
    theta = rng.dirichlet(np.ones(data.shape[1]), size=n_components).T
    pi = np.ones(n_components) / n_components
    history = []
    for _ in range(limit):
        scores = data @ np.log(theta + eps) + np.log(pi + eps)
        gamma = np.exp(scores - np.logaddexp.reduce(scores, axis=1, keepdims=True))
        gamma = gamma / gamma.sum(axis=1, keepdims=True)
        theta = _update(data, gamma, theta, alpha, floor, steps, eps, regularization)
        pi = gamma.sum(axis=0)
        pi /= pi.sum()
        scores = data @ np.log(theta + eps) + np.log(pi + eps)
        ll = float(np.logaddexp.reduce(scores, axis=1).sum())
        if not np.isfinite(ll):
            raise FloatingPointError("Nonfinite mixture log-likelihood")
        history.append(ll)
        if len(history) >= 2 and abs(history[-1] - history[-2]) < 1e-4:
            break
    # Keep the final E-step weights unchanged for pilot calibration.
    active = (pi > 1e-3) & (gamma.max(axis=0) > 1e-3)
    if not np.any(active):
        raise ValueError("No components survived pruning. Reduce n_components.")
    if not np.all(active):
        theta, gamma = theta[:, active], gamma[:, active]
    return theta.T, gamma, np.asarray(history)


def fit_mixture(
    data,
    n_components,
    seed,
    beta,
    alpha,
    floor,
    pilot_iter,
    max_iter,
    m_step_iter,
    regularization="hill_floor",
):
    if regularization == "none":
        alpha = 0.0
    elif alpha is None:
        _, preliminary, _ = _em(
            data, n_components, seed, 0.0, None, pilot_iter, m_step_iter, "none"
        )
        alpha = float(beta * positive_median(effective_counts(data, preliminary)))
        del preliminary
    profiles, gamma, history = _em(
        data, n_components, seed, alpha, floor, max_iter, m_step_iter, regularization
    )
    return profiles, gamma, history, alpha
