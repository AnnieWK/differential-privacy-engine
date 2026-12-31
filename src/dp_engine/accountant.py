"""Privacy-budget accountant with basic and advanced composition.

Every released query costs (epsilon, delta). The accountant tracks the total
privacy loss of everything released so far and REFUSES a query that would push
the total past the budget.

Composition rules implemented
-----------------------------
Basic (sequential) composition, any mix of queries:
    k queries that are (eps_i, delta_i)-DP compose to
    (sum eps_i, sum delta_i)-DP.

Advanced composition (Dwork, Rothblum & Vadhan 2010; Dwork & Roth Thm 3.20),
for k queries that are each (eps, delta)-DP with the SAME eps and delta:
    for any delta' > 0 the k-fold adaptive composition is
    (eps', k*delta + delta')-DP with
    eps' = sqrt(2 k ln(1/delta')) * eps + k * eps * (exp(eps) - 1).

Advanced composition grows like sqrt(k) instead of k, so it wins when k is
large and eps is small, and loses for a few big queries. Both bounds are valid
upper bounds on the same quantity, so a query is allowed if EITHER bound still
fits inside the budget.

Note on delta: advanced composition always adds delta' to the failure
probability, so it can only be used when delta_budget >= k*delta + delta_slack.
With a pure-DP budget (delta_budget = 0) only basic composition applies.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

_TOL = 1e-9  # floating-point slack, e.g. 10 * 0.1 != 1.0 exactly


class BudgetExceededError(RuntimeError):
    """Raised when a query would exceed the privacy budget."""


def basic_composition(queries: list[tuple[float, float]]) -> tuple[float, float]:
    """(sum of epsilons, sum of deltas)."""
    return (
        sum(e for e, _ in queries),
        sum(d for _, d in queries),
    )


def advanced_composition(
    epsilon: float, delta: float, k: int, delta_prime: float
) -> tuple[float, float]:
    """Advanced composition bound for k identical (epsilon, delta)-DP queries.

    Returns (epsilon_total, delta_total).
    """
    if k < 1:
        raise ValueError("k must be >= 1")
    if not 0 < delta_prime < 1:
        raise ValueError("delta_prime must be in (0, 1)")
    eps_total = (
        math.sqrt(2.0 * k * math.log(1.0 / delta_prime)) * epsilon
        + k * epsilon * (math.exp(epsilon) - 1.0)
    )
    return eps_total, k * delta + delta_prime


@dataclass
class PrivacyAccountant:
    epsilon_budget: float
    delta_budget: float = 0.0
    delta_slack: float = 1e-6  # delta' used by advanced composition
    queries: list[tuple[float, float]] = field(default_factory=list)

    def __post_init__(self) -> None:
        if not self.epsilon_budget > 0:
            raise ValueError("epsilon_budget must be > 0")
        if self.delta_budget < 0:
            raise ValueError("delta_budget must be >= 0")

    # -- bounds on what has been spent -----------------------------------
    def _basic(self, queries):
        return basic_composition(queries)

    def _advanced(self, queries):
        """Advanced bound, or None if the queries are not all identical."""
        if len(queries) < 2:
            return None
        first = queries[0]
        if any(q != first for q in queries):
            return None
        return advanced_composition(first[0], first[1], len(queries), self.delta_slack)

    def _fits(self, bound) -> bool:
        eps, delta = bound
        return eps <= self.epsilon_budget + _TOL and delta <= self.delta_budget + _TOL

    def _candidates(self, queries):
        cands = [self._basic(queries)]
        adv = self._advanced(queries)
        if adv is not None:
            cands.append(adv)
        return cands

    # -- public API -------------------------------------------------------
    def can_spend(self, epsilon: float, delta: float = 0.0) -> bool:
        if not epsilon > 0:
            raise ValueError("epsilon must be > 0")
        trial = self.queries + [(epsilon, delta)]
        return any(self._fits(c) for c in self._candidates(trial))

    def spend(self, epsilon: float, delta: float = 0.0) -> None:
        """Record a query's cost, or raise BudgetExceededError (nothing recorded)."""
        if not self.can_spend(epsilon, delta):
            raise BudgetExceededError(
                f"query (epsilon={epsilon}, delta={delta}) would exceed the budget "
                f"(epsilon={self.epsilon_budget}, delta={self.delta_budget}); "
                f"spent so far: {self.spent()}"
            )
        self.queries.append((epsilon, delta))

    def spent_basic(self) -> tuple[float, float]:
        return self._basic(self.queries)

    def spent_advanced(self) -> tuple[float, float] | None:
        return self._advanced(self.queries)

    def spent(self) -> tuple[float, float]:
        """Tightest valid (epsilon, delta) guarantee that fits the budget.

        If no bound fits (cannot happen after spend() succeeded) falls back
        to the basic bound.
        """
        fitting = [c for c in self._candidates(self.queries) if self._fits(c)]
        pool = fitting or [self._basic(self.queries)]
        return min(pool, key=lambda c: c[0])

    def remaining_epsilon(self) -> float:
        return max(self.epsilon_budget - self.spent()[0], 0.0)
