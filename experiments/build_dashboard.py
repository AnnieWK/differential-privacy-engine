"""Build docs/dashboard.html (self-contained) from results/*.csv and the dataset.

Usage: python experiments/build_dashboard.py     (run after the two experiments)
Open docs/dashboard.html in a browser, or host it free with GitHub Pages.
"""
import json, sys
from pathlib import Path

import numpy as np
import pandas as pd

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root / "src"))
from dp_engine.data import EDUCATION_LEVELS, load_adult, synthetic_census  # noqa: E402

adult = root / "data" / "adult.data"
frame, source = (load_adult(adult), "UCI Adult (real)") if adult.exists() else (
    synthetic_census(100_000), "synthetic Adult-like data")
age = frame["age"].to_numpy(dtype=float)
truth = {"n": int(len(frame)), "sum_age": float(np.clip(age, 0, 100).sum()),
         "mean_age": float(age.mean()),
         "hist": {e: int((frame["education"] == e).sum()) for e in EDUCATION_LEVELS}}
util = pd.read_csv(root / "results" / "utility.csv")
util = util[util["query"].isin(["count", "sum", "mean", "histogram_laplace"])]
att = pd.read_csv(root / "results" / "attack.csv")
data = {"source": source, "truth": truth,
        "utility": util.to_dict("records"),
        "attack": json.loads(att.to_json(orient="records"))}
html = (root / "dashboard" / "template.html").read_text(encoding="utf-8")
out = root / "docs" / "dashboard.html"
out.write_text(html.replace("/*DATA*/null", json.dumps(data)), encoding="utf-8")
print("wrote", out, f"({out.stat().st_size/1024:.0f} KB)")
