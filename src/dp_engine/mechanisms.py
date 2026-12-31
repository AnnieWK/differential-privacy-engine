"""Core differential-privacy noise mechanisms.

Privacy model used throughout this project
------------------------------------------
* Guarantee: (epsilon, delta)-differential privacy. Pure epsilon-DP is the
  special case delta = 0 (Laplace mechanism).
* Neighbouring datasets: two datasets are neighbours if one can be obtained
  from the other by ADDING OR REMOVING one record ("unbounded" DP).
  Every sensitivity below is computed under this definition.
* Sensitivity: the most a query's output can change between neighbouring
  datasets. Noise is calibrated to sensitivity / epsilon.

Limitations (state these in the README)
---------------------------------------
This is an educational implementation built on floating-point NumPy sampling.
Naive floating-point Laplace/Gaussian samplers can leak information through
the low-order bits of the output (Mironov, 2012). Production systems use
secure or discrete samplers. Do not use this for real sensitive data.

References
----------
Dwork & Roth, "The Algorithmic Foundations of Differential Privacy" (2014):
Definition 3.3 and Theorem 3.6 (Laplace), Theorem A.1 (Gaussian).
"""

from __future__ import annotations

import math

import numpy as np

Number = float | int
ArrayLike = Number | np.ndarray


def _check_epsilon(epsilon: float) -> None:
    if not epsilon > 0:
        raise ValueError(f"epsilon must be > 0, got {epsilon}")


def _check_sensitivity(sensitivity: float) -> None:
    if not sensitivity > 0:
        raise ValueError(f"sensitivity must be > 0, got {sensitivity}")


def _rng(rng: np.random.Generator | None) -> np.random.Generator:
    return rng if rng is not None else np.random.default_rng()


def _finish(out: np.ndarray) -> float | np.ndarray:
    """Return a plain float for scalar results, an array otherwise."""
    return float(out) if out.ndim == 0 else out


def clip(values: ArrayLike, lower: float, upper: float) -> np.ndarray:
    """Clamp values into [lower, upper] so each record's influence is bounded.

    Clipping is what makes sums and means have finite sensitivity. The bounds
    must be chosen WITHOUT looking at the private data (use domain knowledge,
    e.g. age in [0, 100]), otherwise the bounds themselves leak information.
    """
    if not lower < upper:
        raise ValueError(f"need lower < upper, got [{lower}, {upper}]")
    return np.clip(np.asarray(values, dtype=float), lower, upper)


def laplace_scale(sensitivity: float, epsilon: float) -> float:
    """Scale b = sensitivity / epsilon of the Laplace noise."""
    _check_sensitivity(sensitivity)
    _check_epsilon(epsilon)
    return sensitivity / epsilon


def gaussian_sigma(l2_sensitivity: float, epsilon: float, delta: float) -> float:
    """Noise std for the classical Gaussian mechanism.

    sigma = l2_sensitivity * sqrt(2 ln(1.25 / delta)) / epsilon

    This closed form (Dwork & Roth, Theorem A.1) is only valid for
    0 < epsilon < 1, so larger epsilon is rejected rather than silently
    giving a weaker guarantee than claimed. For epsilon >= 1 use the
    analytic Gaussian mechanism (Balle & Wang, 2018), a good extension.
    """
    _check_sensitivity(l2_sensitivity)
    if not 0 < epsilon < 1:
        raise ValueError(
            "classical Gaussian mechanism requires 0 < epsilon < 1, "
            f"got {epsilon}"
        )
    if not 0 < delta < 1:
        raise ValueError(f"delta must be in (0, 1), got {delta}")
    return l2_sensitivity * math.sqrt(2.0 * math.log(1.25 / delta)) / epsilon


def laplace_mechanism(
    value: ArrayLike,
    sensitivity: float,
    epsilon: float,
    rng: np.random.Generator | None = None,
) -> float | np.ndarray:
    """Release value + Laplace(sensitivity / epsilon) noise.

    `sensitivity` is the L1 sensitivity of the query. Satisfies
    epsilon-DP (delta = 0).
    """
    scale = laplace_scale(sensitivity, epsilon)
    value = np.asarray(value, dtype=float)
    noise = _rng(rng).laplace(loc=0.0, scale=scale, size=value.shape)
    return _finish(value + noise)


def gaussian_mechanism(
    value: ArrayLike,
    l2_sensitivity: float,
    epsilon: float,
    delta: float,
    rng: np.random.Generator | None = None,
) -> float | np.ndarray:
    """Release value + N(0, sigma^2) noise. Satisfies (epsilon, delta)-DP.

    `l2_sensitivity` is the L2 sensitivity of the query.
    """
    sigma = gaussian_sigma(l2_sensitivity, epsilon, delta)
    value = np.asarray(value, dtype=float)
    noise = _rng(rng).normal(loc=0.0, scale=sigma, size=value.shape)
    return _finish(value + noise)
