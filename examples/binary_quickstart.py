"""Binary BAC on scikit-learn's breast cancer data (no external files needed).

Run from the repository root after installing the package:

    pip install -e .
    python examples/binary_quickstart.py
"""

import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.linear_model import LogisticRegression

from bac_analysis import BalancedAccuracyCurve

data = load_breast_cancer(as_frame=True)
frame = pd.concat([data.data, data.target.rename("target")], axis=1)  # label = last column

bac = BalancedAccuracyCurve(
    model=LogisticRegression(max_iter=3000),
    classifier_name="LogisticRegression",
    random_state=0,
)

# Ratio axis: training sets with 10%, 20%, ..., 90% minority-class share,
# each evaluated on a fixed, class-balanced holdout (30 objects per class).
# The minority pool must supply 90% of N0 = int(2.33 * holdout size) objects.
result = bac.analyze_dataset(
    dataset=frame,
    dataset_name="BreastCancer",
    iterations=20,
    test_count_per_class=30,
    binary_x_axis="ratio",
    save_outputs=False,
    plot=False,
)

print(f"Normalized BAC AUC: {result.normalized_auc:.4f}")
print(result.summary_table[["positive_ratio", "mean_accuracy", "std_accuracy"]])
