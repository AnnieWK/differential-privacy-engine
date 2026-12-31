"""PrivateDataset: the only way analysts touch the data.

Each method charges the accountant FIRST. If the budget is exhausted the query
is refused before any computation reads the data.
"""

from __future__ import annotations

from collections.abc import Callable, Hashable, Sequence

import numpy as np
import pandas as pd

from .accountant import PrivacyAccountant
from .queries import dp_count, dp_histogram, dp_mean, dp_sum

Predicate = Callable[[pd.DataFrame], "pd.Series"]


class PrivateDataset:
    def __init__(
        self,
        frame: pd.DataFrame,
        accountant: PrivacyAccountant,
        rng: np.random.Generator | None = None,
    ) -> None:
        self._frame = frame
        self.accountant = accountant
        self._rng = rng if rng is not None else np.random.default_rng()

    def _view(self, where: Predicate | None) -> pd.DataFrame:
        # `where` must be a fixed, public predicate (not chosen from the
        # private data). Filtering keeps sensitivities unchanged.
        return self._frame if where is None else self._frame[where(self._frame)]

    def count(self, epsilon: float, where: Predicate | None = None) -> float:
        self.accountant.spend(epsilon)
        return dp_count(self._view(where), epsilon, self._rng)

    def sum(
        self, column: str, lower: float, upper: float, epsilon: float,
        where: Predicate | None = None,
    ) -> float:
        self.accountant.spend(epsilon)
        return dp_sum(self._view(where)[column].to_numpy(), lower, upper, epsilon, self._rng)

    def mean(
        self, column: str, lower: float, upper: float, epsilon: float,
        where: Predicate | None = None,
    ) -> float:
        self.accountant.spend(epsilon)  # dp_mean spends epsilon/2 + epsilon/2 internally
        return dp_mean(self._view(where)[column].to_numpy(), lower, upper, epsilon, self._rng)

    def histogram(
        self, column: str, bins: Sequence[Hashable], epsilon: float,
        delta: float | None = None, where: Predicate | None = None,
    ) -> dict[Hashable, float]:
        self.accountant.spend(epsilon, delta or 0.0)
        return dp_histogram(
            self._view(where)[column].tolist(), bins, epsilon, delta, self._rng
        )
