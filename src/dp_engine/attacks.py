"""Empirical membership-inference attack against the noisy outputs.

Threat model (the one DP is designed to withstand)
--------------------------------------------------
The attacker knows every record EXCEPT one target, and knows the target's
value. They see the noisy sum(s) and must guess whether the target is in the
dataset. We use a likelihood-ratio style threshold test: guess "member" if the
(average) noisy output is above the midpoint of the two possible true sums.
For symmetric, unimodal noise this midpoint test is optimal for equal priors.

Measured quantity: advantage = TPR - FPR (0 = guessing, 1 = perfect attack).

What theory says (verify these in tests and the README)
-------------------------------------------------------
* Any epsilon-DP release gives advantage <= (e^eps - 1) / (e^eps + 1) = tanh(eps/2).
* One Laplace query with scale b and true shift d: the midpoint test has
  FPR = 0.5 * exp(-d / (2b)) and TPR = 1 - FPR, so advantage = 1 - exp(-d / (2b)).
* One Gaussian query with std sigma and shift d: advantage = erf(d / (2 sigma sqrt 2)).
"""

from __future__ import annotations

import math

import numpy as np

from .mechanisms import clip, gaussian_mechanism, gaussian_sigma
from .queries import dp_sum


def dp_epsilon_advantage_bound(epsilon: float) -> float:
    """Upper bound on ANY attacker's advantage against an epsilon-DP release."""
    return math.tanh(epsilon / 2.0)


def laplace_advantage(shift: float, scale: float) -> float:
    """Exact advantage of the midpoint test against one Laplace release."""
    return 1.0 - math.exp(-shift / (2.0 * scale))


def gaussian_advantage(shift: float, sigma: float) -> float:
    """Exact advantage of the midpoint test against one Gaussian release."""
    return math.erf(shift / (2.0 * sigma * math.sqrt(2.0)))


def _summarise(out_obs: np.ndarray, in_obs: np.ndarray, threshold: float) -> dict:
    fpr = float(np.mean(out_obs > threshold))  # says "member" when target absent
    tpr = float(np.mean(in_obs > threshold))   # says "member" when target present
    # standard error of (TPR - FPR); the two rates come from independent samples
    se = math.sqrt(tpr * (1 - tpr) / len(in_obs) + fpr * (1 - fpr) / len(out_obs))
    return {"tpr": tpr, "fpr": fpr, "advantage": tpr - fpr, "advantage_se": se}


def laplace_sum_attack(
    epsilon_per_query: float,
    k: int = 1,
    trials: int = 4000,
    n: int = 500,
    upper: float = 100.0,
    target_value: float = 100.0,
    seed: int = 0,
) -> dict:
    """Attack k repeated dp_sum releases (Laplace), averaging the k outputs.

    Runs the real dp_sum end-to-end, so a wrong sensitivity in the
    implementation would show up as advantage above the theoretical bound.
    The target value defaults to the clipping bound (the worst case).
    """
    rng = np.random.default_rng(seed)
    base = rng.integers(20, 60, size=n).astype(float)  # attacker knows these
    with_target = np.append(base, target_value)
    s_out = float(clip(base, 0.0, upper).sum())
    s_in = float(clip(with_target, 0.0, upper).sum())
    threshold = (s_out + s_in) / 2.0

    def observe(data: np.ndarray) -> np.ndarray:
        obs = np.empty(trials)
        for t in range(trials):
            obs[t] = np.mean([dp_sum(data, 0.0, upper, epsilon_per_query, rng) for _ in range(k)])
        return obs

    res = _summarise(observe(base), observe(with_target), threshold)
    shift = s_in - s_out
    scale = upper / epsilon_per_query
    res.update(
        epsilon_per_query=epsilon_per_query,
        k=k,
        epsilon_total_basic=k * epsilon_per_query,
        dp_bound=dp_epsilon_advantage_bound(k * epsilon_per_query),
        exact_single_query=laplace_advantage(shift, scale) if k == 1 else float("nan"),
    )
    return res


def gaussian_sum_attack(
    epsilon: float,
    delta: float = 1e-5,
    trials: int = 200_000,
    upper: float = 100.0,
    target_value: float = 100.0,
    seed: int = 0,
) -> dict:
    """Attack a single Gaussian-mechanism release of a clipped sum."""
    rng = np.random.default_rng(seed)
    shift = float(min(max(target_value, 0.0), upper))
    s_out = 20_000.0
    out_obs = gaussian_mechanism(np.full(trials, s_out), upper, epsilon, delta, rng)
    in_obs = gaussian_mechanism(np.full(trials, s_out + shift), upper, epsilon, delta, rng)
    res = _summarise(out_obs, in_obs, s_out + shift / 2.0)
    sigma = gaussian_sigma(upper, epsilon, delta)
    res.update(epsilon=epsilon, delta=delta, exact_single_query=gaussian_advantage(shift, sigma))
    return res
