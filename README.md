# balanced-accuracy-curve

[![Tests](https://github.com/MMlyn920/balanced-accuracy-curve/actions/workflows/tests.yml/badge.svg)](https://github.com/MMlyn920/balanced-accuracy-curve/actions/workflows/tests.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE.txt)

`bac_analysis` is a Python library that computes the **Balanced Accuracy Curve (BAC)**: it retrains a classifier on training sets with different class compositions and measures its accuracy on a fixed, class-balanced holdout set. The normalized area under that curve summarizes how well a classifier's own decision rule (its `predict`) tolerates class imbalance in the training data.

BAC complements ROC and precision-recall analysis. ROC-AUC and PR-AUC measure how well a single trained model *ranks* objects by sweeping a threshold over continuous scores. BAC instead varies the *training data* and keeps the model's decision rule. It needs only hard predictions from a scikit-learn-compatible estimator (`fit`/`predict`), so it also works for classifiers without probability or score outputs (e.g. hard-voting ensembles, rule-based models). It gives one curve and one summary number for both binary and multiclass problems, and shows how accuracy changes as the training data become imbalanced.

BAC is computationally expensive: a run fits the model `levels * iterations` times (e.g. 9 x 100 = 900 fits with the binary defaults).

## Installation

Requires Python >= 3.10.

```bash
pip install git+https://github.com/MMlyn920/balanced-accuracy-curve.git
```

or, from a clone (editable install, with test dependencies):

```bash
git clone https://github.com/MMlyn920/balanced-accuracy-curve.git
cd balanced-accuracy-curve
pip install -e ".[dev]"
```

Dependencies: NumPy >= 2.0, pandas >= 2.0, matplotlib >= 3.7, scikit-learn >= 1.3.

## Quick start

```python
import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.linear_model import LogisticRegression
from bac_analysis import BalancedAccuracyCurve

data = load_breast_cancer(as_frame=True)
frame = pd.concat([data.data, data.target.rename("target")], axis=1)  # label in the last column

bac = BalancedAccuracyCurve(model=LogisticRegression(max_iter=3000), random_state=0)
result = bac.analyze_dataset(
    dataset=frame,
    dataset_name="BreastCancer",
    iterations=20,            # training sets drawn per level
    test_count_per_class=30,  # balanced holdout: 30 objects of each class
    save_outputs=False,
    plot=False,
)

print(result.normalized_auc)   # normalized BAC AUC in [0, 1]
print(result.summary_table)    # mean / std / min / max accuracy per level
```

Runnable examples are in [`examples/`](examples):

- [`examples/binary_quickstart.py`](examples/binary_quickstart.py): binary ratio axis.
- [`examples/multiclass_quickstart.py`](examples/multiclass_quickstart.py): multiclass entropy axis, default and constrained sampling.

## How it works

For one call of `analyze_dataset`:

1. **Fixed balanced holdout.** `test_count_per_class` objects of every class are drawn once and reused for all fits. Because every class has the same number of test objects, plain accuracy on this holdout equals *balanced accuracy* (the mean per-class recall).
2. **Training compositions.** The rest of the data forms the training pool. For each level on the x-axis, `iterations` training sets with the prescribed class composition are drawn without replacement. The nominal training size is `N0 = int(train_size_multiplier * holdout_size)` (default multiplier 2.33).
3. **Fit and evaluate.** For every training set the estimator is cloned (`sklearn.base.clone`), features are standardized with a scaler fitted on that training set only (`scale_features=True`), and the accuracy of `predict` on the holdout is recorded.
4. **Curve and area.** The mean accuracy per level forms the curve; its trapezoidal area over the explicit x values, divided by the width of the x range, is the **normalized BAC AUC** (the average height of the curve). A classifier that always predicts one class scores `1/K`.

### X-axes

| Task | Axis | Levels (default) | Meaning |
|---|---|---|---|
| Binary | `binary_x_axis="ratio"` (default) | 0.1, 0.2, ..., 0.9 | Share of the minority class (of the whole dataset) in the training set |
| Binary | `binary_x_axis="entropy"` | 0.47, 0.55, ..., 0.95, 1.0 | Normalized binary entropy of the training composition; each level < 1 is evaluated at both ratios *p* and 1 - *p* |
| Multiclass (K > 2) | entropy (automatic) | 0.1, 0.2, ..., 1.0 | Normalized Shannon entropy *H / ln K* of the training class distribution |

For the binary entropy axis, `binary_entropy_mode="directional"` (default) keeps both directions on one axis (left of x = 1: minority class under-represented; right: over-represented), while `"merged"` pools the two directions at each entropy level. When level 1.0 is included, both modes give the same area up to rounding; without it they differ.

In multiclass mode each training composition is sampled as the best of `entropy_candidate_count` (default 512) Dirichlet draws closest to the target entropy, with a fresh draw per iteration, so the dominant class varies between iterations.

### Multiclass options

At low entropy, the default multiclass sampler can produce training sets that lack some classes (a missing class cannot be predicted, so its recall is 0), and for larger K its Dirichlet(1) candidates may not reach low entropies at all. Three optional constructor arguments handle this; their defaults keep the default sampler:

| Option | Default | Effect |
|---|---|---|
| `min_class_count=c` | `0` | Every class gets at least `c` training objects in every fit; candidates come from a mixture of Dirichlet concentrations (1, 0.3, 0.1, 0.03) so low entropies are reachable. |
| `fixed_train_size` | `False` | One training size for all levels, `min(N0, min_k a_k + (K - 1)c)` (`a_k`: pool size of class k), removing the confound between imbalance and training size. Use together with `min_class_count >= 1`; on its own it warns. |
| `unreachable_entropy` | `"keep"` | Levels below the lowest entropy reachable with every class present are kept at their nominal x (`"keep"`), raised to that floor (`"clip"`), or removed (`"drop"`). `"clip"`/`"drop"` require `min_class_count >= 1`. |

Recommended setting for multiclass evaluation: `min_class_count=1, unreachable_entropy="clip"`; add `fixed_train_size=True` to rule out training-size effects (at the price of smaller training sets on small datasets). With `"clip"`, the area is taken over `[max(floor, lowest level), 1]`, so it is not directly comparable with an area over the default `[0.1, 1]`.

## API

### `BalancedAccuracyCurve(model, ...)`

| Parameter | Default | Description |
|---|---|---|
| `model` | (required) | Unfitted scikit-learn-compatible estimator (must be accepted by `sklearn.base.clone`, i.e. provide `get_params`, `fit`, `predict`). |
| `classifier_name` | class name | Name used in output files and plots. |
| `random_state` | `42` | Seed of the generator used for all *sampling* (holdout, training sets, Dirichlet candidates). Seed stochastic estimators separately via their own `random_state`. |
| `scale_features` | `True` | Standardize features per fit (scaler fitted on the training set only). |
| `train_size_multiplier` | `2.33` | Nominal training size `N0 = int(multiplier * holdout_size)`. |
| `entropy_candidate_count` | `512` | Candidate distributions per multiclass draw. |
| `min_class_count`, `fixed_train_size`, `unreachable_entropy` | `0`, `False`, `"keep"` | Multiclass options, see above. Ignored for binary tasks. |

### `analyze_dataset(dataset, dataset_name, ...)` -> `BACAnalysisResult`

| Parameter | Default | Description |
|---|---|---|
| `dataset` | (required) | A pandas `DataFrame`, a file path or a URL (see *Input data*). |
| `dataset_name` | (required) | Name used in tables, file names and plot titles. |
| `label_column` | `-1` | Position of the label column (negative indices allowed). |
| `iterations` | `100` | Training sets drawn per training composition. |
| `test_count_per_class` | `50` | Holdout objects per class. |
| `balance_levels` | `None` | Custom levels for the active axis (`None` = defaults above). |
| `binary_x_axis`, `binary_entropy_mode` | `"ratio"`, `"directional"` | Binary axis selection. |
| `output_directory`, `save_outputs` | `None`, `True` | With both set, the summary and raw tables are written as CSV (and, with `plot=True`, the plot as PNG). |
| `plot`, `show_plot` | `True`, `False` | Draw the curve; display it interactively. |
| `csv_sep`, `table_sep`, `header` | `","`, `" "`, `None` | File parsing options. |

`analyze_many(datasets, **kwargs)` runs `analyze_dataset` for a `{name: dataset}` dictionary. Because the instance's random generator is shared, results of later datasets depend on the call order.

### `BACAnalysisResult`

`normalized_auc`, `raw_auc` (area with accuracy in percent), `ratio_min`/`ratio_max` (extent of the x-axis used), `holdout_size`, `iterations_per_ratio`, `summary_table` (one row per level), `raw_scores_table` (one row per fit; in multiclass mode with per-class training counts and target/sampled/realized entropies in nats) and the output file paths. With the constrained multiclass options the summary table also contains `entropy_floor`, `mean_train_size` and `requested_entropy_levels`.

### Input data

- Files are read without a header row by default (`header=None`); pass `header=0` for files with column names. `.csv` files use `csv_sep`; other files and all URLs are read with `pandas.read_table` using `table_sep` (default: a space).
- The label is selected by column position (`label_column`); all other columns are used as features.
- A `DataFrame` with a non-unique index is reset to a fresh index with a warning (rows are selected by index label).
- Every class needs at least `test_count_per_class` objects, and in binary mode the training pool must contain enough minority objects for the highest ratio (`int(N0 * 0.9)` with the defaults); otherwise a `ValueError` explains which count is missing.

## Running the tests

```bash
pip install -e ".[dev]"
pytest
```

The tests also run without pytest, using the standard library's unittest: `PYTHONPATH=src python -m unittest discover -s tests`.

## Citation

If you use this software, please cite it via [`CITATION.cff`](CITATION.cff) (GitHub's "Cite this repository" button) and the paper that introduced the Balanced Accuracy Curve:

> A. Weiss, M. Młyński, P. Artiemjew. *About Classifiers Quality Assessment: Balanced Accuracy Curve (BAC) as an alternative for ROC and PR Curve.* Proceedings of the 17th Conference on Computer Science and Intelligence Systems, ACSIS vol. 30, pp. 149-156, 2022. https://doi.org/10.15439/2022F262

## License

Released under the [MIT License](LICENSE.txt).

## Support

Questions, bug reports and feature requests: please open an issue at https://github.com/MMlyn920/balanced-accuracy-curve/issues.
