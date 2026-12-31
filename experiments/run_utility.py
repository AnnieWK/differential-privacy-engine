"""Utility vs privacy: error as a function of epsilon, query type and dataset size.

Uses data/adult.data (real UCI Adult) when present, otherwise synthetic data.
    python experiments/run_utility.py
    python experiments/run_utility.py --adult path/to/adult.data
"""
import argparse, sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from dp_engine import dp_count, dp_histogram, dp_mean, dp_sum  # noqa: E402
from dp_engine.data import AGE_BOUNDS, EDUCATION_LEVELS, load_adult, synthetic_census  # noqa: E402

EPSILONS = [0.01, 0.03, 0.1, 0.3, 0.9, 3.0]
SIZES = [1_000, 10_000, 30_000, 100_000]  # sizes larger than the dataset are skipped
TRIALS = 300
DELTA = 1e-5


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--adult", default=None,
                    help="path to UCI adult.data (default: data/adult.data if present, else synthetic)")
    ap.add_argument("--out", default="results")
    args = ap.parse_args()
    out = Path(args.out); out.mkdir(exist_ok=True)

    default_adult = Path(__file__).resolve().parents[1] / "data" / "adult.data"
    adult_path = args.adult or (str(default_adult) if default_adult.exists() else None)
    pool = load_adult(adult_path) if adult_path else synthetic_counts_pool()
    source = "UCI Adult (real)" if adult_path else "SYNTHETIC (adult-like)"
    rng = np.random.default_rng(0)
    lo, hi = AGE_BOUNDS
    bins = EDUCATION_LEVELS
    rows = []

    for n in SIZES:
        if n > len(pool):
            print(f"skipping n={n}: dataset has only {len(pool)} rows"); continue
        frame = pool.sample(n=n, random_state=0)
        age = frame["age"].to_numpy(dtype=float)
        edu = frame["education"].tolist()
        t_count, t_sum, t_mean = len(age), float(np.clip(age, lo, hi).sum()), float(age.mean())
        t_hist = np.array([edu.count(b) for b in bins], dtype=float)

        for eps in EPSILONS:
            errs = {"count": [], "sum": [], "mean": [], "histogram_laplace": [], "histogram_gaussian": []}
            for _ in range(TRIALS):
                errs["count"].append(abs(dp_count(age, eps, rng) - t_count))
                errs["sum"].append(abs(dp_sum(age, lo, hi, eps, rng) - t_sum))
                errs["mean"].append(abs(dp_mean(age, lo, hi, eps, rng) - t_mean))
                h = dp_histogram(edu, bins, eps, rng=rng)
                errs["histogram_laplace"].append(np.abs(np.array([h[b] for b in bins]) - t_hist).sum())
                if eps < 1:
                    g = dp_histogram(edu, bins, eps, delta=DELTA, rng=rng)
                    errs["histogram_gaussian"].append(np.abs(np.array([g[b] for b in bins]) - t_hist).sum())
            truth = {"count": t_count, "sum": t_sum, "mean": t_mean,
                     "histogram_laplace": n, "histogram_gaussian": n}
            for q, e in errs.items():
                if e:
                    mae = float(np.mean(e))
                    rows.append({"query": q, "n": n, "epsilon": eps, "mae": mae,
                                 "rel_error": mae / truth[q]})
        print("done n =", n)

    df = pd.DataFrame(rows)
    df.to_csv(out / "utility.csv", index=False)

    queries = ["count", "sum", "mean", "histogram_laplace"]
    fig, axes = plt.subplots(1, 4, figsize=(17, 4), sharex=True)
    for ax, q in zip(axes, queries):
        for n in SIZES:
            d = df[(df["query"] == q) & (df["n"] == n)]
            if len(d):
                ax.plot(d["epsilon"], d["rel_error"], marker="o", label=f"n={n:,}")
        ax.set_xscale("log"); ax.set_yscale("log")
        ax.set_title(q.replace("_", " ")); ax.set_xlabel("epsilon")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("relative error (MAE / true value)")
    axes[0].legend()
    fig.suptitle(f"Utility vs privacy - {source}")
    fig.tight_layout()
    fig.savefig(out / "utility_vs_epsilon.png", dpi=140)

    # Laplace vs Gaussian histogram (only eps < 1 is valid for the classical Gaussian)
    fig2, ax2 = plt.subplots(figsize=(6, 4))
    n_ref = max(s for s in SIZES if s <= len(pool))
    for q, style in [("histogram_laplace", "o-"), ("histogram_gaussian", "s--")]:
        d = df[(df["query"] == q) & (df["n"] == n_ref) & (df["epsilon"] < 1)]
        ax2.plot(d["epsilon"], d["mae"], style, label=q.split("_")[1])
    ax2.set_xscale("log"); ax2.set_yscale("log")
    ax2.set_xlabel("epsilon"); ax2.set_ylabel("total L1 error over 16 bins")
    ax2.set_title(f"Histogram: Laplace vs Gaussian (delta={DELTA}, n={n_ref:,})")
    ax2.legend(); ax2.grid(alpha=0.3); fig2.tight_layout()
    fig2.savefig(out / "histogram_laplace_vs_gaussian.png", dpi=140)
    (out / "SOURCE.txt").write_text(f"utility results generated on: {source}\n")
    print("wrote", out)


def synthetic_counts_pool() -> pd.DataFrame:
    return synthetic_census(100_000, seed=0)


if __name__ == "__main__":
    main()
