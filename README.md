# dp-engine: a differential-privacy analytics engine

**Author:** Annabel Wenaome Kaba

A small, tested Python/NumPy engine that answers counts, sums, means and
histograms over a private dataset with **(ε, δ)-differential privacy**, tracks a
**privacy budget** across queries, and **refuses to answer** once the budget is
spent. It also ships an **empirical membership-inference attack** to check that
the noise really does limit what an attacker can learn.

> Educational implementation. It uses floating-point NumPy noise, which has
> known leakage problems (Mironov, 2012). Do not use it on real sensitive data.
> See [Limitations](#limitations).

![architecture](docs/architecture.png)

## The problem this solves

Organisations such as statistics offices, hospitals and tech companies want to
publish or share **statistics** about sensitive data without exposing any
individual. Removing names is not enough, and neither is publishing only
aggregates:

* **Re-identification:** "anonymised" records can be matched to people through
  other data (Sweeney 2000 on ZIP/birth date/sex; Narayanan & Shmatikov 2008 on
  the Netflix Prize data).
* **Differencing attack:** ask for the total income of everyone, then the total
  income of everyone except one person, and subtract. Two harmless-looking
  aggregates reveal one person's exact value.
* **Membership inference:** from released numbers alone, an attacker can
  sometimes tell whether a particular person is in the dataset.

**Differential privacy** answers this with a provable guarantee: adding noise
calibrated to how much one person can change a query means the output looks
almost the same whether or not any single person is in the data. The price is
accuracy, and the guarantee weakens with every extra query.

This project implements that idea end to end and measures it:

1. noise mechanisms and queries with correct sensitivities,
2. a **privacy budget** that stops analysts from asking unlimited questions
   (the differencing attack above needs many queries),
3. an experiment showing how much **accuracy** each level of privacy costs,
4. an **attack** that tests whether the noise really protects a person, and
   shows leakage growing when the same query is repeated.

**What it does and does not solve:** it demonstrates and verifies the core
techniques on a small scale. It is not production-grade (see
[Limitations](#limitations)); it does not protect against someone who already
has access to the raw data, and it does not decide what privacy level (ε) is
appropriate for a real release. That is a policy decision.

## Why I built this

I wanted to understand privacy-preserving analytics by implementing the
mechanisms and the budget accounting myself, and then *attacking* my own system
to see what the guarantee means in practice, instead of only using a library.


## Quickstart

```bash
pip install --user -r requirements.txt      # or use a virtual environment
python run_tests.py                         # 33 tests; expect "failed: 0"
python experiments/run_utility.py           # uses data/adult.data (real UCI Adult)
python experiments/run_attack.py            # membership-inference experiments
python experiments/build_dashboard.py       # rebuilds docs/dashboard.html
```

**Data:** `data/adult.data` is the real UCI Adult census extract (32,561 rows),
included with its `adult.names` documentation; see [`data/README.md`](data/README.md)
for source, citation and the synthetic generator used for offline/CI runs.

**Dashboard:** open `docs/dashboard.html` in a browser (no server needed). It has a
privacy-budget playground, the measured utility curves and the attack results.

```python
import numpy as np
from dp_engine import PrivateDataset, PrivacyAccountant, BudgetExceededError
from dp_engine.data import synthetic_census, EDUCATION_LEVELS

acct = PrivacyAccountant(epsilon_budget=1.0, delta_budget=1e-5)
ds = PrivateDataset(synthetic_census(10_000), acct, np.random.default_rng(0))

ds.count(0.2)                                   # noisy row count
ds.mean("age", 0, 100, 0.3)                     # bounds must be public, not read from data
ds.histogram("education", EDUCATION_LEVELS, 0.4)
try:
    ds.count(0.5)                               # would exceed the budget
except BudgetExceededError as e:
    print("refused:", e)
```

## Privacy model

* **Guarantee:** (ε, δ)-DP. Laplace gives pure ε-DP; Gaussian gives (ε, δ)-DP.
* **Neighbouring datasets:** differ by adding or removing one record.
* **Sensitivities:** count = 1; clipped sum = max(|lower|, |upper|); histogram
  over fixed public bins = 1 (L1 and L2); mean = noisy sum + noisy count, each at ε/2.
* **Budget:** every query is charged *before* the data is read. Basic composition
  covers any mix of queries; advanced composition (√k growth) applies when all
  queries share the same (ε, δ) and the budget has room for δ' (default 1e-6).
* Proofs and derivations: [`docs/derivations.md`](docs/derivations.md).

## Results

All numbers below were produced on the **real UCI Adult data** (32,561 rows) by
`experiments/run_utility.py` and `experiments/run_attack.py`; the raw tables are in
`results/*.csv`. Interactive version: `docs/dashboard.html`.

### Utility vs privacy

Relative error (mean absolute error / true value) at ε = 0.1, 300 trials per cell,
Laplace mechanism, on random subsamples of Adult:

| Query | n = 1,000 | n = 10,000 | n = 30,000 |
|---|---|---|---|
| count | 0.97 % | 0.10 % | 0.033 % |
| sum of age (clipped to [0,100]) | 2.3 % | 0.26 % | 0.084 % |
| mean age | 6.0 % (≈2.4 years) | 0.55 % (≈0.21 years) | 0.18 % (≈0.07 years) |
| histogram (16 education bins, total L1 error / n) | 14 % | 1.6 % | 0.51 % |

Error falls roughly as 1/(n·ε): ten times more data buys the same accuracy at a
tenth of the privacy cost. Small datasets with small ε are nearly useless: the mean
age at n = 1,000 and ε = 0.01 is off by about 23 years.

**Laplace vs Gaussian histograms** (ε = 0.1, δ = 1e-5): the Gaussian mechanism was
3.4 to 3.8 times less accurate (total L1 error 48 % vs 14 % of n at n = 1,000, and
6.0 % vs 1.6 % at n = 10,000). For a low-sensitivity query like a histogram, Laplace
noise is smaller: at δ = 1e-5 the Gaussian standard deviation is about 4.85/ε against
about 1.41/ε for Laplace.

![utility](results/utility_vs_epsilon.png)

### Membership-inference attack

Attacker knows every record except one target (whose value is at the clipping
bound, the worst case) and tests "is the target in the data?" from the noisy sum.
Advantage = TPR − FPR. 20,000 trials per setting (standard error ≈ 0.005). The attack
runs on its own small test dataset (it needs a known target record), so it does not
depend on the Adult data.

| ε (one Laplace query) | empirical advantage | exact theory 1 − e^(−ε/2) | DP upper bound tanh(ε/2) |
|---|---|---|---|
| 0.1 | 0.047 | 0.049 | 0.050 |
| 0.5 | 0.223 | 0.221 | 0.245 |
| 1.0 | 0.395 | 0.394 | 0.462 |
| 4.0 | 0.863 | 0.865 | 0.964 |

* Empirical results match the exact formula within about one standard error and
  stay under the ε-DP bound, which is evidence the sensitivities and noise scales
  in the code are right (a wrong sensitivity would push the attack above the bound).
* **Repeating a query leaks more:** querying the same sum k times at ε = 0.25
  each (total ε = 0.25k by basic composition) and averaging raises the attacker's
  advantage from 0.10 (k = 1) to 0.28 (k = 16). That is exactly what the budget
  accountant exists to prevent.
* The averaging attacker is **well below** the DP bound at large k (0.28 vs 0.96 at
  total ε = 4). The bound is worst-case over all attackers and basic composition is
  loose, so a gap here does not mean the bound is wrong, only that this attacker is
  not optimal.
* A target whose value is below the clipping bound is harder to detect (advantage
  0.03 at value 5, 0.40 at value 100, with ε = 1).

![attack](results/attack_advantage.png)

## Tests

`make test` runs 33 tests, including statistical checks that the noise has the
theoretical variance, that composition formulas match the textbook, that the
accountant refuses over-budget queries (including a floating-point edge case),
and that the attack matches the exact theory.

## Limitations

* **Floating-point noise** can leak through low-order bits; production systems use
  secure or discrete samplers. Not hardened against timing or side channels.
* Classical Gaussian formula only for ε < 1 (the code rejects larger ε). The
  analytic Gaussian mechanism would remove this limit.
* Clipping bounds must be chosen from public knowledge. Too tight biases the
  answer, too wide adds noise.
* Advanced composition is used only for identical (ε, δ) queries. Tighter
  heterogeneous bounds and Rényi/zCDP accounting are not implemented.
* One privacy unit = one row. If one person has several rows, the guarantee
  protects rows, not people.
* The attack covers sums on a known-everything-but-one-record threat model; it is
  an empirical sanity check, not a proof.

## Project layout

```
src/dp_engine/   mechanisms.py  queries.py  accountant.py  engine.py  attacks.py  data.py
tests/           unit, statistical and integration tests
experiments/     run_utility.py  run_attack.py  build_dashboard.py
data/            adult.data + adult.names (real), synthetic_census.csv, README.md
docs/            architecture.png  derivations.md  dashboard.html
dashboard/       template.html (source of docs/dashboard.html)
results/         csv + figures (SOURCE.txt says which dataset made them)
```

## References

* Dwork & Roth, *The Algorithmic Foundations of Differential Privacy* (2014)
* Dwork, Rothblum & Vadhan, *Boosting and Differential Privacy* (2010)
* Mironov, *On Significance of the Least Significant Bits for Differential Privacy* (2012)
* Becker & Kohavi (1996), *Adult* data set, UCI Machine Learning Repository
* Balle & Wang, *Improving the Gaussian Mechanism for Differential Privacy* (2018)
