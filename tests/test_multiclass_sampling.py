"""Tests for the opt-in multiclass sampling options of BalancedAccuracyCurve.

Runs with ``python -m unittest discover -s tests`` (or pytest, if installed).
"""

import unittest

import numpy as np
import pandas as pd
from sklearn.datasets import load_iris, load_wine
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression

from bac_analysis import BalancedAccuracyCurve


def _frame(loader) -> pd.DataFrame:
    d = loader(as_frame=True)
    return pd.concat([d.data, d.target.rename("target")], axis=1)


IRIS = _frame(load_iris)
WINE = _frame(load_wine)


def _run(data, iterations=20, seed=0, model=None, **opts):
    bac = BalancedAccuracyCurve(
        model=model or DummyClassifier(strategy="most_frequent"),
        random_state=seed,
        **opts,
    )
    return bac.analyze_dataset(
        dataset=data,
        dataset_name="t",
        iterations=iterations,
        test_count_per_class=20,
        save_outputs=False,
        plot=False,
    )


def _class_counts(raw: pd.DataFrame) -> np.ndarray:
    cols = [c for c in raw.columns if c.startswith("class_") and c.endswith("_train_count")]
    return raw[cols].to_numpy()


class TestDefaultSampler(unittest.TestCase):
    def test_default_mode_allows_missing_classes(self):
        # Low-entropy training sets may lack classes.
        res = _run(IRIS)
        self.assertTrue((_class_counts(res.raw_scores_table) == 0).any())
        self.assertNotIn("requested_entropy_levels", res.raw_scores_table.columns)

    def test_default_is_deterministic(self):
        a = _run(WINE, model=LogisticRegression(max_iter=2000), seed=3)
        b = _run(WINE, model=LogisticRegression(max_iter=2000), seed=3)
        pd.testing.assert_frame_equal(a.raw_scores_table, b.raw_scores_table)


class TestMinClassCount(unittest.TestCase):
    def test_every_class_present_every_fit(self):
        for m in (1, 3):
            res = _run(IRIS, min_class_count=m)
            self.assertGreaterEqual(_class_counts(res.raw_scores_table).min(), m)

    def test_counts_sum_to_train_size(self):
        raw = _run(WINE, min_class_count=1).raw_scores_table
        np.testing.assert_array_equal(_class_counts(raw).sum(axis=1), raw["train_size"])

    def test_levels_kept_by_default(self):
        res = _run(IRIS, min_class_count=1)
        np.testing.assert_allclose(res.summary_table["entropy_level"], np.arange(1, 11) / 10)


class TestFixedTrainSize(unittest.TestCase):
    def test_constant_train_size(self):
        with self.assertWarns(UserWarning):  # fixed size without min_class_count warns
            raw0 = _run(WINE, min_class_count=0, fixed_train_size=True).raw_scores_table
        raw1 = _run(WINE, min_class_count=1, fixed_train_size=True).raw_scores_table
        for raw in (raw0, raw1):
            self.assertEqual(raw["train_size"].nunique(), 1)

    def test_fixed_size_formula(self):
        # Wine pool after a 20-per-class holdout: 39 / 51 / 28 -> min 28; K=3, m=1 -> 30.
        raw = _run(WINE, min_class_count=1, fixed_train_size=True).raw_scores_table
        self.assertEqual(int(raw["train_size"].iloc[0]), 28 + 2 * 1)


class TestUnreachableEntropy(unittest.TestCase):
    def test_clip_raises_low_levels_to_floor(self):
        res = _run(IRIS, min_class_count=1, fixed_train_size=True, unreachable_entropy="clip")
        summary = res.summary_table
        floor = summary["entropy_floor"].iloc[0]
        self.assertGreater(floor, 0.1)
        self.assertAlmostEqual(summary["entropy_level"].min(), round(floor, 6), places=6)
        self.assertTrue((summary["entropy_level"] >= floor - 1e-6).all())
        # Several requested levels collapse onto the floor.
        self.assertIn(",", summary["requested_entropy_levels"].iloc[0])

    def test_drop_removes_low_levels(self):
        res = _run(IRIS, min_class_count=1, fixed_train_size=True, unreachable_entropy="drop")
        floor = res.summary_table["entropy_floor"].iloc[0]
        self.assertTrue((res.summary_table["entropy_level"] >= floor - 1e-9).all())
        self.assertLess(len(res.summary_table), 10)

    def test_realized_entropy_close_to_target_above_floor(self):
        res = _run(WINE, min_class_count=1, fixed_train_size=True, unreachable_entropy="clip",
                   iterations=30)
        s = res.summary_table
        err = np.abs(s["mean_realized_entropy"] - s["target_entropy"]) / np.log(3)
        self.assertLess(err.max(), 0.05)

    def test_variable_size_clip_hits_target(self):
        # Without fixed_train_size the floor must still be reachable for every draw.
        res = _run(IRIS, min_class_count=1, unreachable_entropy="clip", iterations=30)
        s = res.summary_table
        err = np.abs(s["mean_realized_entropy"] - s["target_entropy"]) / np.log(3)
        self.assertLess(err.max(), 0.05)
        self.assertGreater(s["entropy_floor"].iloc[0], 0.2)


class TestValidation(unittest.TestCase):
    def test_invalid_options(self):
        with self.assertRaises(ValueError):
            BalancedAccuracyCurve(model=DummyClassifier(), min_class_count=-1)
        with self.assertRaises(ValueError):
            BalancedAccuracyCurve(model=DummyClassifier(), unreachable_entropy="bogus")
        with self.assertRaises(ValueError):
            BalancedAccuracyCurve(model=DummyClassifier(), unreachable_entropy="clip")

    def test_bool_and_float_min_count_rejected(self):
        for bad in (True, 1.0, None):
            with self.assertRaises(ValueError):
                BalancedAccuracyCurve(model=DummyClassifier(), min_class_count=bad)

    def test_drop_keeps_level_equal_to_reported_floor(self):
        res = _run(IRIS, min_class_count=1, fixed_train_size=True, unreachable_entropy="clip")
        floor = round(res.summary_table["entropy_floor"].iloc[0], 6)
        bac = BalancedAccuracyCurve(model=DummyClassifier(), random_state=0, min_class_count=1,
                                    fixed_train_size=True, unreachable_entropy="drop")
        r = bac.analyze_dataset(dataset=IRIS, dataset_name="t", iterations=2,
                                test_count_per_class=20, balance_levels=[floor, 1.0],
                                save_outputs=False, plot=False)
        self.assertEqual(len(r.summary_table), 2)

    def test_degenerate_pool_warns(self):
        small = IRIS.groupby("target").head(21).reset_index(drop=True)  # 1 object/class in pool
        with self.assertWarns(RuntimeWarning):
            _run(small, min_class_count=1, iterations=1)

    def test_too_large_min_count(self):
        with self.assertRaises(ValueError):
            _run(IRIS, min_class_count=31)  # Iris pool has 30 objects per class


class TestInputAndWarnings(unittest.TestCase):
    def test_duplicated_index_is_reset_and_holdout_balanced(self):
        dup = pd.concat([IRIS, IRIS.sample(frac=1.0, random_state=1)])  # index 0..149 twice
        self.assertFalse(dup.index.is_unique)
        with self.assertWarns(UserWarning):
            res = _run(dup, iterations=2)
        self.assertEqual(res.holdout_size, 3 * 20)

    def test_unique_non_range_index_unchanged(self):
        shuffled = IRIS.sample(frac=1.0, random_state=2)  # unique, non-monotonic index
        a = _run(shuffled, iterations=2, seed=4)
        b = _run(shuffled.copy(), iterations=2, seed=4)
        pd.testing.assert_frame_equal(a.raw_scores_table, b.raw_scores_table)

    def test_fixed_train_size_without_min_count_warns(self):
        with self.assertWarns(UserWarning):
            BalancedAccuracyCurve(model=DummyClassifier(), fixed_train_size=True)


if __name__ == "__main__":
    unittest.main()
