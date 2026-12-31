"""Membership-inference attack results: empirical advantage vs theory.

Usage: python experiments/run_attack.py
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from dp_engine.attacks import (  # noqa: E402
    dp_epsilon_advantage_bound, gaussian_sum_attack, laplace_sum_attack,
)

out = Path("results"); out.mkdir(exist_ok=True)
TRIALS = 20000

# Experiment A: one query, vary epsilon (Laplace) - empirical vs exact vs DP bound
rows = []
for eps in [0.1, 0.25, 0.5, 1.0, 2.0, 4.0]:
    r = laplace_sum_attack(eps, k=1, trials=TRIALS, seed=1)
    rows.append({"experiment": "A_single_laplace", "epsilon_total": eps,
                 "empirical_advantage": r["advantage"], "se": r["advantage_se"],
                 "exact_theory": r["exact_single_query"],
                 "dp_upper_bound": dp_epsilon_advantage_bound(eps)})
for eps in [0.1, 0.25, 0.5, 0.9]:
    r = gaussian_sum_attack(eps, delta=1e-5, seed=1)
    rows.append({"experiment": "A_single_gaussian", "epsilon_total": eps,
                 "empirical_advantage": r["advantage"], "se": r["advantage_se"],
                 "exact_theory": r["exact_single_query"],
                 "dp_upper_bound": dp_epsilon_advantage_bound(eps)})

# Experiment B: fixed per-query epsilon, repeat the query k times and average
for k in [1, 2, 4, 8, 16]:
    r = laplace_sum_attack(0.25, k=k, trials=5000, seed=2)
    rows.append({"experiment": "B_repeated_queries", "epsilon_total": r["epsilon_total_basic"],
                 "k": k, "empirical_advantage": r["advantage"], "se": r["advantage_se"],
                 "dp_upper_bound": r["dp_bound"]})

# Experiment C: target value smaller than the clipping bound (weaker signal)
for tv in [100, 50, 20, 5]:
    r = laplace_sum_attack(1.0, k=1, trials=TRIALS, target_value=float(tv), seed=3)
    rows.append({"experiment": "C_target_value", "epsilon_total": 1.0, "target_value": tv,
                 "empirical_advantage": r["advantage"], "se": r["advantage_se"],
                 "exact_theory": r["exact_single_query"],
                 "dp_upper_bound": dp_epsilon_advantage_bound(1.0)})

df = pd.DataFrame(rows)
df.to_csv(out / "attack.csv", index=False)

fig, ax = plt.subplots(1, 2, figsize=(11, 4))
A = df[df.experiment == "A_single_laplace"]
G = df[df.experiment == "A_single_gaussian"]
eps_grid = np.linspace(0.05, 4, 100)
ax[0].plot(eps_grid, np.tanh(eps_grid / 2), "k--", label="epsilon-DP upper bound tanh(eps/2)")
ax[0].plot(eps_grid, 1 - np.exp(-eps_grid / 2), "g:", label="exact theory (Laplace)")
ax[0].plot(A.epsilon_total, A.empirical_advantage, "o", label="empirical Laplace")
ax[0].plot(G.epsilon_total, G.empirical_advantage, "s", label="empirical Gaussian (delta=1e-5)")
ax[0].set_xlabel("epsilon"); ax[0].set_ylabel("attack advantage (TPR - FPR)")
ax[0].set_title("One query: attack advantage vs epsilon"); ax[0].legend(); ax[0].grid(alpha=0.3)

B = df[df.experiment == "B_repeated_queries"]
ax[1].plot(B.epsilon_total, B.dp_upper_bound, "k--", label="DP bound at total basic epsilon = k*0.25")
ax[1].plot(B.epsilon_total, B.empirical_advantage, "o-", label="averaging attacker")
ax[1].set_xlabel("total epsilon spent (basic composition)"); ax[1].set_ylabel("attack advantage")
ax[1].set_title("Repeating the same query leaks more"); ax[1].legend(); ax[1].grid(alpha=0.3)
fig.tight_layout(); fig.savefig(out / "attack_advantage.png", dpi=140)
print(df.round(4).to_string(index=False))
