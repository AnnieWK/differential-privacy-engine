"""Differentially private queries built on the noise mechanisms.

Sensitivities (add/remove-one-record neighbouring datasets)
-----------------------------------------------------------
* count:      1
* sum:        max(|lower|, |upper|) after clipping values to [lower, upper]
* mean:       no direct bound; computed as noisy_sum / noisy_count, spending
              epsilon / 2 on each (sequential composition)
* histogram:  1 in both L1 and L2. One record lands in exactly one bin, so
              adding/removing it changes one count by 1. The bins are
              disjoint, so the full epsilon applies to the whole histogram
              (parallel composition), not epsilon per bin.

Post-processing (clamping, rounding) never weakens the guarantee.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Hashable, Sequence

import numpy as np

from .mechanisms import clip, gaussian_mechanism, laplace_mechanism


def dp_count(
    data: Sequence | np.ndarray,
    epsilon: float,
    rng: np.random.Generator | None = None,
) -> float:
    """Noisy number of records. Sensitivity 1."""
    return laplace_mechanism(len(data), 1.0, epsilon, rng)


def dp_sum(
    values: Sequence[float] | np.ndarray,
    lower: float,
    upper: float,
    epsilon: float,
    rng: np.random.Generator | None = None,
) -> float:
    """Noisy sum of values clipped to [lower, upper].

    Under add/remove neighbours, adding a record changes the sum by at most
    max(|lower|, |upper|), so that is the sensitivity.
    """
    clipped = clip(values, lower, upper)
    sensitivity = max(abs(lower), abs(upper))
    return laplace_mechanism(clipped.sum(), sensitivity, epsilon, rng)


def dp_mean(
    values: Sequence[float] | np.ndarray,
    lower: float,
    upper: float,
    epsilon: float,
    rng: np.random.Generator | None = None,
) -> float:
    """Noisy mean = noisy_sum / noisy_count, each with epsilon / 2.

    The total cost is epsilon (sequential composition). The result is
    clamped into [lower, upper] as free post-processing, and the noisy count
    is floored at 1 to avoid dividing by zero or a negative number.
    """
    half = epsilon / 2.0
    noisy_sum = dp_sum(values, lower, upper, half, rng)
    noisy_count = dp_count(values, half, rng)
    mean = noisy_sum / max(noisy_count, 1.0)
    return float(np.clip(mean, lower, upper))


def dp_histogram(
    data: Sequence[Hashable],
    bins: Sequence[Hashable],
    epsilon: float,
    delta: float | None = None,
    rng: np.random.Generator | None = None,
    clamp_nonnegative: bool = True,
) -> dict[Hashable, float]:
    """Noisy histogram over a FIXED, PUBLIC list of bins.

    The bins must not depend on the private data. Listing only the categories
    that happen to appear would itself leak who is in the dataset. Records
    outside `bins` are ignored.

    With delta=None the Laplace mechanism is used (epsilon-DP). With a delta
    the Gaussian mechanism is used ((epsilon, delta)-DP, needs epsilon < 1).
    """
    index = {b: i for i, b in enumerate(bins)}
    tally = Counter(data)
    counts = np.array([tally.get(b, 0) for b in bins], dtype=float)

    if delta is None:
        noisy = laplace_mechanism(counts, 1.0, epsilon, rng)
    else:
        noisy = gaussian_mechanism(counts, 1.0, epsilon, delta, rng)

    noisy = np.asarray(noisy, dtype=float)
    if clamp_nonnegative:
        noisy = np.maximum(noisy, 0.0)
    return {b: float(noisy[i]) for b, i in index.items()}
