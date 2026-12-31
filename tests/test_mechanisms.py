import math

import numpy as np

from dp_engine import (
    clip,
    dp_count,
    dp_histogram,
    dp_mean,
    dp_sum,
    gaussian_mechanism,
    gaussian_sigma,
    laplace_mechanism,
    laplace_scale,
)


def raises(exc, fn, *args, **kwargs):
    try:
        fn(*args, **kwargs)
    except exc:
        return True
    return False


def test_clip_bounds_values():
    out = clip([-5, 0, 50, 200], 0, 100)
    assert out.min() == 0 and out.max() == 100


def test_clip_rejects_bad_bounds():
    assert raises(ValueError, clip, [1, 2], 5, 5)


def test_laplace_scale():
    assert laplace_scale(2.0, 0.5) == 4.0


def test_laplace_noise_matches_theory():
    rng = np.random.default_rng(0)
    scale = laplace_scale(1.0, 0.5)  # b = 2
    samples = laplace_mechanism(np.zeros(200_000), 1.0, 0.5, rng)
    assert abs(samples.mean()) < 0.05
    # Var(Laplace(b)) = 2 b^2
    assert abs(samples.var() - 2 * scale**2) / (2 * scale**2) < 0.03


def test_gaussian_sigma_formula():
    expected = 1.0 * math.sqrt(2 * math.log(1.25 / 1e-5)) / 0.5
    assert math.isclose(gaussian_sigma(1.0, 0.5, 1e-5), expected)


def test_gaussian_noise_matches_theory():
    rng = np.random.default_rng(1)
    sigma = gaussian_sigma(1.0, 0.5, 1e-5)
    samples = gaussian_mechanism(np.zeros(200_000), 1.0, 0.5, 1e-5, rng)
    assert abs(samples.std() - sigma) / sigma < 0.02


def test_gaussian_rejects_epsilon_ge_1_and_bad_delta():
    assert raises(ValueError, gaussian_sigma, 1.0, 1.0, 1e-5)
    assert raises(ValueError, gaussian_sigma, 1.0, 0.5, 0.0)


def test_invalid_epsilon_and_sensitivity():
    assert raises(ValueError, laplace_mechanism, 1.0, 1.0, 0.0)
    assert raises(ValueError, laplace_mechanism, 1.0, 0.0, 1.0)


def test_same_seed_is_reproducible():
    a = laplace_mechanism(10.0, 1.0, 1.0, np.random.default_rng(7))
    b = laplace_mechanism(10.0, 1.0, 1.0, np.random.default_rng(7))
    assert a == b


def test_scalar_in_scalar_out_array_in_array_out():
    assert isinstance(laplace_mechanism(3.0, 1.0, 1.0), float)
    assert laplace_mechanism(np.ones(4), 1.0, 1.0).shape == (4,)


def test_dp_count_unbiased():
    rng = np.random.default_rng(2)
    data = list(range(1000))
    est = np.mean([dp_count(data, 1.0, rng) for _ in range(5000)])
    assert abs(est - 1000) < 0.2


def test_dp_sum_clips_outliers():
    rng = np.random.default_rng(3)
    values = [10, 20, 30, 1_000_000]  # outlier clipped to 100
    est = np.mean([dp_sum(values, 0, 100, 1.0, rng) for _ in range(5000)])
    assert abs(est - 160) < 3  # 10 + 20 + 30 + 100


def test_dp_sum_sensitivity_on_neighbouring_datasets():
    # Adding one extreme record moves the true (clipped) sum by <= max(|lo|,|hi|)
    base = [10.0, 20.0, 30.0]
    neighbour = base + [1e9]
    diff = clip(neighbour, 0, 100).sum() - clip(base, 0, 100).sum()
    assert diff <= 100


def test_dp_mean_close_on_large_data_and_within_bounds():
    rng = np.random.default_rng(4)
    values = rng.integers(20, 60, size=50_000)
    est = dp_mean(values, 0, 100, 1.0, rng)
    assert abs(est - values.mean()) < 1.0
    assert 0 <= est <= 100


def test_dp_mean_tiny_dataset_stays_in_bounds():
    rng = np.random.default_rng(5)
    for _ in range(200):
        assert 0 <= dp_mean([50.0], 0, 100, 0.1, rng) <= 100


def test_histogram_uses_public_bins_and_ignores_others():
    rng = np.random.default_rng(6)
    data = ["a"] * 500 + ["b"] * 300 + ["zzz"] * 50
    h = dp_histogram(data, ["a", "b", "c"], 1.0, rng=rng)
    assert set(h) == {"a", "b", "c"}  # "zzz" not a bin, "c" empty but present
    assert abs(h["a"] - 500) < 15 and abs(h["b"] - 300) < 15
    assert all(v >= 0 for v in h.values())


def test_histogram_gaussian_path():
    rng = np.random.default_rng(8)
    data = ["a"] * 500 + ["b"] * 300
    h = dp_histogram(data, ["a", "b"], 0.5, delta=1e-5, rng=rng)
    assert abs(h["a"] - 500) < 60
