"""Multiclass BAC on scikit-learn's wine data (no external files needed).

The x-axis is the normalized Shannon entropy of the training class distribution.
The second run uses the constrained sampling options, which keep every class in
every training set and use a constant training size.

    pip install -e .
    python examples/multiclass_quickstart.py
"""

import pandas as pd
from sklearn.datasets import load_wine
from sklearn.ensemble import RandomForestClassifier

from bac_analysis import BalancedAccuracyCurve

data = load_wine(as_frame=True)
frame = pd.concat([data.data, data.target.rename("target")], axis=1)

common = dict(
    dataset=frame,
    dataset_name="Wine",
    iterations=20,
    test_count_per_class=20,
    save_outputs=False,
    plot=False,
)

default = BalancedAccuracyCurve(
    model=RandomForestClassifier(n_estimators=100, random_state=0),
    random_state=0,
).analyze_dataset(**common)

constrained = BalancedAccuracyCurve(
    model=RandomForestClassifier(n_estimators=100, random_state=0),
    random_state=0,
    min_class_count=1,          # every class present in every training set
    fixed_train_size=True,      # same training size at every entropy level
    unreachable_entropy="clip", # levels below the reachable floor are raised to it
).analyze_dataset(**common)

print(f"Default sampler     BAC AUC: {default.normalized_auc:.4f}")
print(f"Constrained sampler BAC AUC: {constrained.normalized_auc:.4f}"
      f" (entropy floor {constrained.summary_table['entropy_floor'].iloc[0]:.3f})")
print(constrained.summary_table[["entropy_level", "mean_train_size", "mean_accuracy"]])
