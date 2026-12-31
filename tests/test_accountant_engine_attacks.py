import math

import numpy as np

from dp_engine import (
    BudgetExceededError,
    PrivacyAccountant,
    PrivateDataset,
    advanced_composition,
    basic_composition,
)
from dp_engine.attacks import (
    dp_epsilon_advantage_bound,
    gaussian_sum_attack,
    laplace_sum_attack,
)
from dp_engine.data import synthetic_census


def raises(exc, fn, *args, **kwargs):
    try:
        fn(*args, **kwargs)
    except exc:
        return True
    return False


# ---- composition formulas ----
def test_basic_composition_sums():
    eps, delta = basic_composition([(0.1, 0.0), (0.2, 1e-6), (0.3, 1e-6)])
    assert math.isclose(eps, 0.6) and math.isclose(delta, 2e-6)


def test_advanced_composition_formula():
    eps, d, k, dp = 0.1, 1e-7, 100, 1e-6
    expected_eps = math.sqrt(2 * k * math.log(1 / dp)) * eps + k * eps * (math.exp(eps) - 1)
    got = advanced_composition(eps, d, k, dp)
    assert math.isclose(got[0], expected_eps) and math.isclose(got[1], k * d + dp)


def test_advanced_beats_basic_for_many_small_queries():
    adv_eps, _ = advanced_composition(0.01, 0.0, 1000, 1e-6)
    assert adv_eps < 1000 * 0.01


def test_advanced_loses_for_few_large_queries():
    adv_eps, _ = advanced_composition(1.0, 0.0, 2, 1e-6)
    assert adv_eps > 2 * 1.0


# ---- accountant ----
def test_basic_accountant_refuses_over_budget():
    acc = PrivacyAccountant(epsilon_budget=1.0)
    acc.spend(0.5)
    acc.spend(0.5)
    assert raises(BudgetExceededError, acc.spend, 0.1)
    assert len(acc.queries) == 2  # refused query not recorded


def test_floating_point_tolerance():
    acc = PrivacyAccountant(epsilon_budget=1.0)
    for _ in range(10):
        acc.spend(0.1)  # 10 * 0.1 is 1.0000000000000002 in floats
    assert raises(BudgetExceededError, acc.spend, 0.1)


def test_advanced_composition_allows_more_queries_when_delta_available():
    pure = PrivacyAccountant(epsilon_budget=2.0, delta_budget=0.0)
    approx = PrivacyAccountant(epsilon_budget=2.0, delta_budget=1e-5, delta_slack=1e-6)

    def count_allowed(acc):
        n = 0
        while acc.can_spend(0.01):
            acc.spend(0.01)
            n += 1
            if n > 10_000:
                break
        return n

    assert count_allowed(pure) == 200            # basic: 2.0 / 0.01
    assert count_allowed(approx) > 200           # advanced kicks in


def test_advanced_not_used_for_mixed_queries():
    acc = PrivacyAccountant(epsilon_budget=5.0, delta_budget=1e-5)
    acc.spend(0.1)
    acc.spend(0.2)
    assert acc.spent_advanced() is None


def test_pure_dp_budget_never_uses_advanced():
    acc = PrivacyAccountant(epsilon_budget=1.0, delta_budget=0.0)
    for _ in range(5):
        acc.spend(0.1)
    # advanced needs delta_slack > 0 of budget, so spent() is the basic bound
    assert acc.spent() == acc.spent_basic()


# ---- engine ----
def test_engine_refuses_when_budget_exhausted():
    frame = synthetic_census(2000, seed=1)
    ds = PrivateDataset(frame, PrivacyAccountant(1.0), np.random.default_rng(0))
    ds.count(0.4)
    ds.mean("age", 0, 100, 0.4)
    assert raises(BudgetExceededError, ds.count, 0.4)
    # a smaller query that still fits is allowed
    ds.count(0.2)


def test_engine_histogram_charges_delta():
    frame = synthetic_census(2000, seed=2)
    acc = PrivacyAccountant(1.0, delta_budget=1e-5)
    ds = PrivateDataset(frame, acc, np.random.default_rng(0))
    ds.histogram("income", ["<=50K", ">50K"], 0.5, delta=1e-5)
    assert acc.spent_basic()[1] == 1e-5
    assert raises(BudgetExceededError, ds.histogram, "income", ["<=50K", ">50K"], 0.1, 1e-5)


def test_engine_where_predicate():
    frame = synthetic_census(5000, seed=3)
    ds = PrivateDataset(frame, PrivacyAccountant(50.0), np.random.default_rng(0))
    true = int((frame["age"] > 40).sum())
    est = ds.count(20.0, where=lambda f: f["age"] > 40)
    assert abs(est - true) < 2


# ---- attacks ----
def test_laplace_attack_matches_exact_theory_and_respects_bound():
    for eps in (0.5, 1.0, 2.0):
        r = laplace_sum_attack(eps, k=1, trials=3000, seed=11)
        assert abs(r["advantage"] - r["exact_single_query"]) < 0.05
        assert r["advantage"] <= dp_epsilon_advantage_bound(eps) + 0.05


def test_attack_advantage_grows_with_repeated_queries():
    # theory: ~0.22 for one query vs ~0.38 for the average of eight at eps=0.5
    a1 = laplace_sum_attack(0.5, k=1, trials=2000, seed=5)["advantage"]
    a8 = laplace_sum_attack(0.5, k=8, trials=2000, seed=5)["advantage"]
    assert a8 > a1 + 0.08


def test_attack_with_small_target_value_is_weaker():
    big = laplace_sum_attack(1.0, trials=3000, target_value=100.0, seed=7)["advantage"]
    small = laplace_sum_attack(1.0, trials=3000, target_value=10.0, seed=7)["advantage"]
    assert small < big


def test_gaussian_attack_matches_exact_theory():
    r = gaussian_sum_attack(0.8, delta=1e-5, trials=100_000, seed=3)
    assert abs(r["advantage"] - r["exact_single_query"]) < 0.01
