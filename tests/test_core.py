"""Core behavior of BalancedAccuracyCurve for binary tasks and shared machinery."""

import unittest

import numpy as np
import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression

from bac_analysis import BACAnalysisResult, BalancedAccuracyCurve


def _frame():
    d = load_breast_cancer(as_frame=True)
    return pd.concat([d.data, d.target.rename("target")], axis=1)


BREAST = _frame()


def _run(model=None, seed=0, **kwargs):
    bac = BalancedAccuracyCurve(
        model=model or LogisticRegression(max_iter=3000), random_state=seed
    )
    params = dict(
        dataset=BREAST,
        dataset_name="breast",
        iterations=5,
        test_count_per_class=30,  # minority pool of 182 supports r=0.9 (N0=139)
        save_outputs=False,
        plot=False,
    )
    params.update(kwargs)
    return bac.analyze_dataset(**params)


class TestBinaryRatioAxis(unittest.TestCase):
    def test_result_type_and_holdout(self):
        res = _run()
        self.assertIsInstance(res, BACAnalysisResult)
        self.assertEqual(res.holdout_size, 60)  # 30 objects per class

    def test_default_levels(self):
        res = _run()
        np.testing.assert_allclose(res.summary_table["positive_ratio"], np.arange(1, 10) / 10)
        self.assertAlmostEqual(res.ratio_min, 0.1)
        self.assertAlmostEqual(res.ratio_max, 0.9)

    def test_constant_training_size(self):
        # n+ = floor(N0 r), n- = floor(N0 (1 - r)) with N0 = int(2.33 * 60) = 139
        res = _run()
        sizes = res.raw_scores_table["train_size"].unique()
        self.assertEqual(len(sizes), 1)
        self.assertIn(int(sizes[0]), (138, 139))

    def test_normalized_auc_is_mean_height_of_curve(self):
        res = _run()
        s = res.summary_table
        x = s["positive_ratio"].to_numpy()
        y = s["mean_accuracy"].to_numpy()
        expected = np.trapezoid(y, x) / (x.max() - x.min())
        self.assertAlmostEqual(res.normalized_auc, expected, places=10)

    def test_constant_predictor_scores_chance(self):
        res = _run(model=DummyClassifier(strategy="most_frequent"))
        self.assertAlmostEqual(res.normalized_auc, 0.5, places=10)

    def test_deterministic_for_fixed_seed(self):
        a = _run(seed=3)
        b = _run(seed=3)
        pd.testing.assert_frame_equal(a.raw_scores_table, b.raw_scores_table)

    def test_single_level(self):
        res = _run(balance_levels=[0.5])
        self.assertAlmostEqual(res.normalized_auc, res.summary_table["mean_accuracy"].iloc[0])


class TestBinaryEntropyAxes(unittest.TestCase):
    def test_directional_and_merged_agree_when_one_included(self):
        d = _run(binary_x_axis="entropy", binary_entropy_mode="directional")
        m = _run(binary_x_axis="entropy", binary_entropy_mode="merged")
        self.assertAlmostEqual(d.normalized_auc, m.normalized_auc, places=4)

    def test_merged_pools_both_directions(self):
        m = _run(binary_x_axis="entropy", binary_entropy_mode="merged", iterations=3)
        counts = m.summary_table["iterations"].to_numpy()
        self.assertTrue((counts[:-1] == 6).all())  # 2I fits per level below 1
        self.assertEqual(counts[-1], 3)  # I fits at entropy 1


class TestValidation(unittest.TestCase):
    def test_invalid_arguments(self):
        with self.assertRaises(ValueError):
            BalancedAccuracyCurve(model=None)
        with self.assertRaises(ValueError):
            _run(iterations=0)
        with self.assertRaises(ValueError):
            _run(binary_x_axis="bogus")
        with self.assertRaises(ValueError):
            _run(balance_levels=[0.0, 0.5])

    def test_holdout_larger_than_class(self):
        with self.assertRaises(ValueError):
            _run(test_count_per_class=10_000)


if __name__ == "__main__":
    unittest.main()
