"""Datasets: loader for the real UCI Adult census data, plus a synthetic generator.

The synthetic generator exists so the project runs offline and in CI. Results
for the README should be produced on the REAL Adult data (see load_adult).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ADULT_COLUMNS = [
    "age", "workclass", "fnlwgt", "education", "education_num", "marital_status",
    "occupation", "relationship", "race", "sex", "capital_gain", "capital_loss",
    "hours_per_week", "native_country", "income",
]

# Public, domain-knowledge bounds (chosen WITHOUT looking at the data).
AGE_BOUNDS = (0.0, 100.0)
HOURS_BOUNDS = (0.0, 100.0)

EDUCATION_LEVELS = [
    "HS-grad", "Some-college", "Bachelors", "Masters", "Assoc-voc",
    "11th", "Assoc-acdm", "10th", "7th-8th", "Prof-school",
    "9th", "12th", "Doctorate", "5th-6th", "1st-4th", "Preschool",
]


def load_adult(path: str | Path) -> pd.DataFrame:
    """Load the UCI Adult file (`adult.data`: comma-separated, no header)."""
    df = pd.read_csv(
        path, header=None, names=ADULT_COLUMNS,
        skipinitialspace=True, na_values="?",
    )
    for col in df.select_dtypes(include="object"):
        df[col] = df[col].str.strip()
    return df


def synthetic_census(n: int, seed: int = 0) -> pd.DataFrame:
    """Adult-like synthetic data: age, hours_per_week, education, income."""
    rng = np.random.default_rng(seed)
    age = np.clip(rng.normal(39, 13, n), 17, 90).round()
    hours = np.clip(rng.normal(40, 12, n), 1, 99).round()
    probs = np.array([32, 22, 16, 5.5, 4.3, 3.6, 3.3, 2.9, 2, 1.8, 1.5, 1.3, 1.2, 1, 0.5, 0.2])
    education = rng.choice(EDUCATION_LEVELS, size=n, p=probs / probs.sum())
    edu_boost = np.isin(education, ["Bachelors", "Masters", "Prof-school", "Doctorate"]) * 1.2
    logit = -5.0 + 0.04 * age + 0.03 * hours + edu_boost
    income = np.where(rng.random(n) < 1 / (1 + np.exp(-logit)), ">50K", "<=50K")
    return pd.DataFrame(
        {"age": age, "hours_per_week": hours, "education": education, "income": income}
    )
