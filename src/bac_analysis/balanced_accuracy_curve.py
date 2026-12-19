from __future__ import annotations

import os
import warnings
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Tuple, Union

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.preprocessing import StandardScaler

DataSource = Union[str, pd.DataFrame]


@dataclass
class BACAnalysisResult:
    dataset_name: str
    classifier_name: str
    normalized_auc: float
    raw_auc: float
    ratio_min: float
    ratio_max: float
    holdout_size: int
    iterations_per_ratio: int
    summary_table: pd.DataFrame
    raw_scores_table: pd.DataFrame
    output_directory: Optional[str] = None
    summary_csv_path: Optional[str] = None
    raw_scores_csv_path: Optional[str] = None
    plot_path: Optional[str] = None


class BalancedAccuracyCurve:
    """
    Balanced Accuracy Curve (BAC) analysis for binary and multiclass classifiers.

    A fixed, class-balanced holdout set is drawn once. The model is then retrained
    on training sets with different class compositions, and its accuracy on the
    holdout is averaged per composition level. The normalized area under the
    resulting curve summarizes how well the model's decision rule tolerates class
    imbalance in the training data.

    Binary tasks use either the share of the minority class in the training set
    (``binary_x_axis="ratio"``) or the normalized binary entropy of the training
    composition (``binary_x_axis="entropy"``). On the entropy axis the
    ``"directional"`` mode keeps the two imbalance directions apart (x > 1: minority
    class over-represented), while ``"merged"`` pools them. Multiclass tasks use the
    normalized Shannon entropy of the training class distribution.
    """

    def __init__(
        self,
        model,
        classifier_name: Optional[str] = None,
        random_state: Optional[int] = 42,
        scale_features: bool = True,
        train_size_multiplier: float = 2.33,
        entropy_candidate_count: int = 512,
        min_class_count: int = 0,
        fixed_train_size: bool = False,
        unreachable_entropy: str = "keep",
    ) -> None:
        """
        Multiclass sampling options (ignored for binary tasks; with the defaults the
        standard Dirichlet(1) sampler is used):

        min_class_count
            Every class receives at least this many training objects in every fit.
            0 (default) allows low-entropy training sets that lack classes.
        fixed_train_size
            Use one training size for every entropy level, chosen so that any
            composition is feasible: ``min(N0, min_k a_k + (K - 1) * min_class_count)``
            with ``a_k`` the pool size of class k. Removes the confound between
            imbalance and training size, at the price of a smaller training set.
        unreachable_entropy
            Entropy levels below the lowest entropy reachable with every class
            present (requires ``min_class_count >= 1``): "keep" (default) samples the
            closest feasible composition, "clip" raises such levels to that floor,
            "drop" removes them. The floor is computed for the training size that is
            feasible whichever class dominates, ``min(N0, min_k a_k + (K - 1) m)``.

        Notes on the constrained mode (``min_class_count > 0`` or ``fixed_train_size``):
        candidate compositions are drawn from a mixture of Dirichlet concentrations
        (``_CONSTRAINED_ALPHAS``) so that low entropies are reachable; this favors
        sparser compositions than the default Dirichlet(1) sampler, so curves of the two
        modes differ partly by composition shape. Without ``fixed_train_size`` the
        feasible size depends on which class dominates, so at low entropy classes with
        large pools dominate more often; ``fixed_train_size=True`` avoids this. With
        "clip"/"drop" the normalized AUC is taken over ``[floor, max level]``, which is
        not directly comparable with an AUC over the default ``[0.1, 1]`` range.
        """
        if model is None:
            raise ValueError("`model` must implement fit/predict.")
        if train_size_multiplier <= 0:
            raise ValueError("`train_size_multiplier` must be > 0.")
        if entropy_candidate_count <= 0:
            raise ValueError("`entropy_candidate_count` must be > 0.")
        if (
            isinstance(min_class_count, bool)
            or not isinstance(min_class_count, (int, np.integer))
            or min_class_count < 0
        ):
            raise ValueError("`min_class_count` must be a non-negative integer.")
        unreachable_entropy = str(unreachable_entropy).strip().lower()
        if unreachable_entropy not in {"keep", "clip", "drop"}:
            raise ValueError("`unreachable_entropy` must be 'keep', 'clip' or 'drop'.")
        if unreachable_entropy != "keep" and min_class_count < 1:
            raise ValueError(
                "`unreachable_entropy` other than 'keep' requires `min_class_count` >= 1."
            )
        if fixed_train_size and min_class_count < 1:
            warnings.warn(
                "`fixed_train_size=True` with `min_class_count=0` switches to the "
                "constrained candidate sampler without a per-class floor: training sets "
                "may lack classes (more often than with the default sampler). Use "
                "`min_class_count>=1` to keep every class.",
                UserWarning,
                stacklevel=2,
            )

        self.model = model
        self.classifier_name = classifier_name or model.__class__.__name__
        self.random_state = random_state
        self.scale_features = scale_features
        self.train_size_multiplier = train_size_multiplier
        self.entropy_candidate_count = int(entropy_candidate_count)
        self.min_class_count = int(min_class_count)
        self.fixed_train_size = bool(fixed_train_size)
        self.unreachable_entropy = unreachable_entropy
        self._rng = np.random.default_rng(random_state)

    def analyze_dataset(
        self,
        dataset: DataSource,
        dataset_name: str,
        label_column: int = -1,
        iterations: int = 100,
        test_count_per_class: int = 50,
        balance_levels: Optional[Iterable[float]] = None,
        binary_x_axis: str = "ratio",
        binary_entropy_mode: str = "directional",
        output_directory: Optional[str] = None,
        save_outputs: bool = True,
        plot: bool = True,
        show_plot: bool = False,
        csv_sep: str = ",",
        table_sep: str = " ",
        header: Optional[int] = None,
    ) -> BACAnalysisResult:
        """
        Run BAC analysis for a single dataset.

        Parameters
        ----------
        dataset
            Local path, URL, or in-memory DataFrame.
        dataset_name
            Name used in outputs (tables/files/plot title).
        label_column
            Target column index (supports negative indexing; default last column).
        iterations
            Number of repeated train/evaluate cycles per x-axis level.
        test_count_per_class
            Balanced holdout size per class.
        balance_levels
            X-axis levels:
            - binary ratio mode: ratio levels in (0, 1)
            - binary entropy mode: normalized entropy levels in (0, 1]
            - multiclass entropy mode: normalized entropy levels in (0, 1]
            If None, mode-specific defaults are used.
        binary_x_axis
            Binary-only axis choice:
            - "ratio": positive-class ratio axis
            - "entropy": normalized entropy axis
        binary_entropy_mode
            Binary-only entropy rendering:
            - "directional" (default): preserves mirrored direction branches
            - "merged": merges symmetric entropy-equivalent branches
        output_directory
            Optional output directory for CSV/plot artifacts.
        save_outputs
            Whether to write summary/raw CSV files (and plot when enabled).
        plot
            Whether to generate BAC plot.
        show_plot
            Whether to display plot interactively.
        csv_sep, table_sep, header
            Input parsing options for file/URL datasets.

        Returns
        -------
        BACAnalysisResult
            Structured result with AUC values, summary/raw tables, and output paths.
        """
        if iterations <= 0:
            raise ValueError("`iterations` must be > 0.")
        if test_count_per_class <= 0:
            raise ValueError("`test_count_per_class` must be > 0.")

        binary_x_axis = str(binary_x_axis).strip().lower()
        if binary_x_axis not in {"ratio", "entropy"}:
            raise ValueError("`binary_x_axis` must be either 'ratio' or 'entropy'.")

        binary_entropy_mode = str(binary_entropy_mode).strip().lower()
        if binary_entropy_mode not in {"directional", "merged"}:
            raise ValueError(
                "`binary_entropy_mode` must be either 'directional' or 'merged'."
            )

        data = self._load_data(
            dataset=dataset,
            csv_sep=csv_sep,
            table_sep=table_sep,
            header=header,
        )
        X_df, y = self._extract_xy(data, label_column=label_column)
        classes, counts = self._resolve_classes(y)
        n_classes = len(classes)

        if n_classes == 2:
            if binary_x_axis == "entropy":
                entropy_levels = self._validate_levels(
                    balance_levels
                    if balance_levels is not None
                    else np.array(
                        [0.47, 0.55, 0.63, 0.71, 0.79, 0.87, 0.95, 1.0], dtype=float
                    ),
                    level_name="entropy level",
                    include_one=True,
                )
                ratio_levels = self._binary_entropy_levels_to_ratios(
                    entropy_levels,
                    include_symmetric=True,
                )
            else:
                entropy_levels = None
                ratio_levels = self._validate_levels(
                    balance_levels
                    if balance_levels is not None
                    else np.arange(0.1, 1.0, 0.1),
                    level_name="balance level",
                    include_one=False,
                )

            summary_df, raw_df, holdout_size = self._analyze_binary(
                dataset_name=dataset_name,
                X_df=X_df,
                y=y,
                classes=classes,
                counts=counts,
                ratios=ratio_levels,
                iterations=iterations,
                test_count_per_class=test_count_per_class,
            )

            if binary_x_axis == "entropy":
                if binary_entropy_mode == "merged":
                    summary_df, raw_df = self._summary_to_binary_entropy_view(raw_df)
                    if entropy_levels is not None:
                        summary_df = summary_df[
                            summary_df["entropy_level"].between(
                                float(np.min(entropy_levels)) - 1e-3,
                                float(np.max(entropy_levels)) + 1e-3,
                            )
                        ].reset_index(drop=True)
                    x_for_auc = summary_df["entropy_level"].to_numpy(dtype=float)
                    plot_x = x_for_auc
                    plot_x_label = (
                        "Normalized entropy of training class distribution (H / log 2)"
                    )
                    plot_title_suffix = "Binary (entropy axis, merged)"
                    directional_entropy_axis = False
                else:
                    summary_df = self._summary_to_binary_directional_entropy_view(
                        summary_df
                    )
                    x_for_auc = summary_df["entropy_directional"].to_numpy(dtype=float)
                    plot_x = x_for_auc
                    plot_x_label = "Directional normalized entropy (x > 1: minority class over-represented)"
                    plot_title_suffix = "Binary (entropy axis, directional)"
                    directional_entropy_axis = True
                entropy_axis = True
            else:
                x_for_auc = summary_df["positive_ratio"].to_numpy(dtype=float)
                plot_x = x_for_auc
                plot_x_label = "Positive class ratio in training set"
                plot_title_suffix = "Binary (ratio axis)"
                entropy_axis = False
                directional_entropy_axis = False
        else:
            # Multiclass: balance_levels are normalized entropy levels in (0, 1].
            x_levels = self._validate_levels(
                balance_levels
                if balance_levels is not None
                else np.arange(0.1, 1.01, 0.1),
                level_name="entropy level",
                include_one=True,
            )
            summary_df, raw_df, holdout_size = self._analyze_multiclass_entropy(
                dataset_name=dataset_name,
                X_df=X_df,
                y=y,
                classes=classes,
                entropy_levels=x_levels,
                iterations=iterations,
                test_count_per_class=test_count_per_class,
            )
            x_for_auc = summary_df["entropy_level"].to_numpy(dtype=float)
            plot_x = x_for_auc
            plot_x_label = (
                "Normalized entropy of training class distribution (H / log K)"
            )
            plot_title_suffix = f"Multiclass (K={n_classes})"
            entropy_axis = True
            directional_entropy_axis = False

        y_percent = summary_df["mean_accuracy_percent"].to_numpy(dtype=float)
        raw_auc, normalized_auc = self._auc_from_xy(x=x_for_auc, y_percent=y_percent)

        ratio_min = float(np.min(x_for_auc)) if len(x_for_auc) else 0.0
        ratio_max = float(np.max(x_for_auc)) if len(x_for_auc) else 0.0

        out_dir = None
        summary_csv_path = None
        raw_scores_csv_path = None
        plot_path = None

        if save_outputs and output_directory:
            out_dir = output_directory
            os.makedirs(out_dir, exist_ok=True)

            summary_csv_path = os.path.join(
                out_dir, f"{self.classifier_name}_{dataset_name}_BAC_summary.csv"
            )
            raw_scores_csv_path = os.path.join(
                out_dir, f"{self.classifier_name}_{dataset_name}_BAC_raw_scores.csv"
            )
            summary_df.to_csv(summary_csv_path, index=False)
            raw_df.to_csv(raw_scores_csv_path, index=False)

        if plot:
            fig = plt.figure(figsize=(8, 5))
            y_vals = summary_df["mean_accuracy"].to_numpy(dtype=float)
            s_vals = summary_df["std_accuracy"].to_numpy(dtype=float)

            plt.plot(plot_x, y_vals, marker="o", linestyle="-")
            plt.fill_between(
                plot_x,
                np.clip(y_vals - s_vals, 0.0, 1.0),
                np.clip(y_vals + s_vals, 0.0, 1.0),
                alpha=0.15,
            )
            plt.title(
                f"BAC Curve - {dataset_name} ({self.classifier_name}, {plot_title_suffix})"
            )
            if entropy_axis and len(plot_x) > 0:
                x_min = float(np.min(plot_x))
                x_max = float(np.max(plot_x))
                if np.isclose(x_min, x_max):
                    pad = 0.01
                else:
                    pad = 0.02 * (x_max - x_min)
                plt.xlim(x_min - pad, x_max + pad)

            if directional_entropy_axis:
                ax = plt.gca()
                ax.axvline(1.0, color="gray", linestyle="--", linewidth=1.0, alpha=0.8)

                tick_candidates = np.array(
                    [0.2, 0.4, 0.6, 0.8, 1.0, 1.2, 1.4, 1.6, 1.8], dtype=float
                )
                left, right = ax.get_xlim()
                ticks = [t for t in tick_candidates if left <= t <= right]
                labels = []
                for t in ticks:
                    if t <= 1.0:
                        labels.append(f"{t:.1f}")
                    else:
                        labels.append(f"{(2.0 - t):.1f}*")
                ax.set_xticks(ticks)
                ax.set_xticklabels(labels)

                ax.text(
                    1.0,
                    0.99,
                    "balanced",
                    transform=ax.get_xaxis_transform(),
                    ha="center",
                    va="top",
                    fontsize=9,
                    color="gray",
                )

            plt.xlabel(plot_x_label)
            plt.ylabel("Accuracy on fixed balanced holdout")
            plt.ylim(0.0, 1.0)
            plt.grid(alpha=0.3)
            plt.annotate(
                f"Normalized BAC AUC = {normalized_auc:.6f}",
                xy=(0.02, 0.04),
                xycoords="axes fraction",
                ha="left",
                va="bottom",
                bbox={"boxstyle": "round", "fc": "white", "ec": "#999", "alpha": 0.9},
            )

            if save_outputs and output_directory:
                plot_path = os.path.join(
                    output_directory,
                    f"{self.classifier_name}_{dataset_name}_BAC_curve.png",
                )
                fig.savefig(plot_path, bbox_inches="tight")

            if show_plot:
                plt.show()
            else:
                plt.close(fig)

        return BACAnalysisResult(
            dataset_name=dataset_name,
            classifier_name=self.classifier_name,
            normalized_auc=float(normalized_auc),
            raw_auc=float(raw_auc),
            ratio_min=ratio_min,
            ratio_max=ratio_max,
            holdout_size=int(holdout_size),
            iterations_per_ratio=iterations,
            summary_table=summary_df,
            raw_scores_table=raw_df,
            output_directory=out_dir,
            summary_csv_path=summary_csv_path,
            raw_scores_csv_path=raw_scores_csv_path,
            plot_path=plot_path,
        )

    def analyze_many(
        self,
        datasets: Dict[str, DataSource],
        **kwargs,
    ) -> Dict[str, BACAnalysisResult]:
        results: Dict[str, BACAnalysisResult] = {}
        for dataset_name, source in datasets.items():
            results[dataset_name] = self.analyze_dataset(
                dataset=source,
                dataset_name=dataset_name,
                **kwargs,
            )
        return results

    def _analyze_binary(
        self,
        dataset_name: str,
        X_df: pd.DataFrame,
        y: pd.Series,
        classes: np.ndarray,
        counts: np.ndarray,
        ratios: np.ndarray,
        iterations: int,
        test_count_per_class: int,
    ) -> Tuple[pd.DataFrame, pd.DataFrame, int]:
        idx_desc = np.argsort(-counts)
        negative_label = classes[idx_desc[0]]  # majority
        positive_label = classes[idx_desc[1]]  # minority

        X_test, y_test, X_pool, y_pool = self._build_balanced_holdout(
            X_df=X_df,
            y=y,
            classes=np.array([negative_label, positive_label], dtype=object),
            test_count_per_class=test_count_per_class,
        )

        holdout_size = len(y_test)
        train_count = int(self.train_size_multiplier * holdout_size)

        pos_idx = y_pool[y_pool == positive_label].index.to_numpy()
        neg_idx = y_pool[y_pool == negative_label].index.to_numpy()

        raw_rows: List[Dict[str, object]] = []
        summary_rows: List[Dict[str, object]] = []

        for ratio in ratios:
            iter_acc: List[float] = []
            iter_acc_percent: List[float] = []

            n_pos = int(train_count * float(ratio))
            n_neg = int(train_count * (1.0 - float(ratio)))

            if n_pos <= 0 or n_neg <= 0:
                raise ValueError(
                    f"Invalid split for ratio={ratio}: positive={n_pos}, negative={n_neg}"
                )
            if n_pos > len(pos_idx) or n_neg > len(neg_idx):
                raise ValueError(
                    "Requested more training samples than available. "
                    f"ratio={ratio}, need pos={n_pos}, neg={n_neg}, "
                    f"have pos={len(pos_idx)}, neg={len(neg_idx)}"
                )

            for iteration_idx in range(iterations):
                chosen_pos = self._rng.choice(pos_idx, size=n_pos, replace=False)
                chosen_neg = self._rng.choice(neg_idx, size=n_neg, replace=False)
                chosen_idx = np.concatenate([chosen_pos, chosen_neg])

                X_train = X_pool.loc[chosen_idx]
                y_train = y_pool.loc[chosen_idx]

                y_pred = self._fit_predict(
                    X_train=X_train, y_train=y_train, X_test=X_test
                )

                acc_percent = self._accuracy_percent(y_test.to_numpy(), y_pred)
                acc = acc_percent / 100.0

                iter_acc.append(acc)
                iter_acc_percent.append(acc_percent)

                raw_rows.append(
                    {
                        "dataset": dataset_name,
                        "classifier": self.classifier_name,
                        "positive_ratio": float(ratio),
                        "negative_ratio": round(1.0 - float(ratio), 4),
                        "iteration": int(iteration_idx + 1),
                        "accuracy": float(acc),
                        "accuracy_percent": float(acc_percent),
                        "train_size": int(len(y_train)),
                        "holdout_size": int(holdout_size),
                    }
                )

            summary_rows.append(
                {
                    "dataset": dataset_name,
                    "classifier": self.classifier_name,
                    "positive_ratio": float(ratio),
                    "negative_ratio": round(1.0 - float(ratio), 4),
                    "mean_accuracy": float(np.mean(iter_acc)),
                    "std_accuracy": float(np.std(iter_acc, ddof=0)),
                    "min_accuracy": float(np.min(iter_acc)),
                    "max_accuracy": float(np.max(iter_acc)),
                    "mean_accuracy_percent": float(np.mean(iter_acc_percent)),
                    "iterations": int(iterations),
                }
            )

        raw_df = (
            pd.DataFrame(raw_rows)
            .sort_values(by=["positive_ratio", "iteration"])
            .reset_index(drop=True)
        )
        summary_df = (
            pd.DataFrame(summary_rows)
            .sort_values(by=["positive_ratio"])
            .reset_index(drop=True)
        )
        return summary_df, raw_df, holdout_size

    def _analyze_multiclass_entropy(
        self,
        dataset_name: str,
        X_df: pd.DataFrame,
        y: pd.Series,
        classes: np.ndarray,
        entropy_levels: np.ndarray,
        iterations: int,
        test_count_per_class: int,
    ) -> Tuple[pd.DataFrame, pd.DataFrame, int]:
        if self.min_class_count > 0 or self.fixed_train_size:
            return self._analyze_multiclass_entropy_constrained(
                dataset_name=dataset_name,
                X_df=X_df,
                y=y,
                classes=classes,
                entropy_levels=entropy_levels,
                iterations=iterations,
                test_count_per_class=test_count_per_class,
            )

        X_test, y_test, X_pool, y_pool = self._build_balanced_holdout(
            X_df=X_df,
            y=y,
            classes=classes,
            test_count_per_class=test_count_per_class,
        )

        holdout_size = len(y_test)
        train_count_base = int(self.train_size_multiplier * holdout_size)
        n_classes = len(classes)
        max_entropy = float(np.log(n_classes))

        class_to_idx = {cls: i for i, cls in enumerate(classes)}
        pool_indices_by_class: List[np.ndarray] = []
        available_counts = np.zeros(n_classes, dtype=int)
        for i, cls in enumerate(classes):
            idx = y_pool[y_pool == cls].index.to_numpy()
            pool_indices_by_class.append(idx)
            available_counts[i] = len(idx)

        if np.any(available_counts == 0):
            raise ValueError(
                "Each class must have at least one sample in the training pool."
            )

        raw_rows: List[Dict[str, object]] = []
        summary_rows: List[Dict[str, object]] = []

        for level in entropy_levels:
            target_entropy = float(level * max_entropy)
            iter_acc: List[float] = []
            iter_acc_percent: List[float] = []
            entropy_realized_values: List[float] = []

            for iteration_idx in range(iterations):
                probs, sampled_entropy = self._sample_prob_vector_with_target_entropy(
                    k=n_classes,
                    target_entropy=target_entropy,
                )

                train_count = self._feasible_train_count_for_probs(
                    probs=probs,
                    available_counts=available_counts,
                    base_train_count=train_count_base,
                )
                if train_count < 2:
                    raise ValueError(
                        "Could not construct a feasible multiclass training size for "
                        f"entropy level {level:.3f}."
                    )

                counts_for_training = self._allocate_counts_for_probs(
                    probs=probs,
                    total_count=train_count,
                    available_counts=available_counts,
                )

                self._ensure_two_classes(counts_for_training, available_counts)

                chosen_indices = []
                for cls_i, take_count in enumerate(counts_for_training):
                    if take_count <= 0:
                        continue
                    idx_pool = pool_indices_by_class[cls_i]
                    chosen = self._rng.choice(
                        idx_pool, size=int(take_count), replace=False
                    )
                    chosen_indices.append(chosen)

                chosen_idx = np.concatenate(chosen_indices)
                X_train = X_pool.loc[chosen_idx]
                y_train = y_pool.loc[chosen_idx]

                y_pred = self._fit_predict(
                    X_train=X_train, y_train=y_train, X_test=X_test
                )

                acc_percent = self._accuracy_percent(y_test.to_numpy(), y_pred)
                acc = acc_percent / 100.0
                realized_probs = counts_for_training / np.sum(counts_for_training)
                realized_entropy = self._entropy(realized_probs)

                iter_acc.append(acc)
                iter_acc_percent.append(acc_percent)
                entropy_realized_values.append(realized_entropy)

                row: Dict[str, object] = {
                    "dataset": dataset_name,
                    "classifier": self.classifier_name,
                    "entropy_level": float(level),
                    "target_entropy": float(target_entropy),
                    "sampled_entropy": float(sampled_entropy),
                    "realized_entropy": float(realized_entropy),
                    "iteration": int(iteration_idx + 1),
                    "accuracy": float(acc),
                    "accuracy_percent": float(acc_percent),
                    "train_size": int(len(y_train)),
                    "holdout_size": int(holdout_size),
                }

                for cls in classes:
                    cls_idx = class_to_idx[cls]
                    row[f"class_{cls}_train_count"] = int(counts_for_training[cls_idx])

                raw_rows.append(row)

            summary_rows.append(
                {
                    "dataset": dataset_name,
                    "classifier": self.classifier_name,
                    "entropy_level": float(level),
                    "target_entropy": float(target_entropy),
                    "mean_realized_entropy": float(np.mean(entropy_realized_values)),
                    "std_realized_entropy": float(
                        np.std(entropy_realized_values, ddof=0)
                    ),
                    "mean_accuracy": float(np.mean(iter_acc)),
                    "std_accuracy": float(np.std(iter_acc, ddof=0)),
                    "min_accuracy": float(np.min(iter_acc)),
                    "max_accuracy": float(np.max(iter_acc)),
                    "mean_accuracy_percent": float(np.mean(iter_acc_percent)),
                    "iterations": int(iterations),
                }
            )

        raw_df = (
            pd.DataFrame(raw_rows)
            .sort_values(by=["entropy_level", "iteration"])
            .reset_index(drop=True)
        )
        summary_df = (
            pd.DataFrame(summary_rows)
            .sort_values(by=["entropy_level"])
            .reset_index(drop=True)
        )
        return summary_df, raw_df, holdout_size

    # Dirichlet concentrations for constrained candidate draws: alpha < 1 puts mass near
    # the simplex vertices, so low-entropy targets (down to the reachable floor) are hit.
    _CONSTRAINED_ALPHAS = (1.0, 0.3, 0.1, 0.03)

    def _analyze_multiclass_entropy_constrained(
        self,
        dataset_name: str,
        X_df: pd.DataFrame,
        y: pd.Series,
        classes: np.ndarray,
        entropy_levels: np.ndarray,
        iterations: int,
        test_count_per_class: int,
    ) -> Tuple[pd.DataFrame, pd.DataFrame, int]:
        """
        Multiclass entropy BAC with ``min_class_count`` / ``fixed_train_size``.

        Each class first receives ``m = min_class_count`` objects; the remaining
        ``N - K*m`` objects are split by a vector ``q`` from the simplex. The class
        distribution is therefore ``pi = (m + (N - K*m) q) / N`` and every class is
        present by construction. ``q`` is the best of ``entropy_candidate_count``
        Dirichlet draws (concentrations ``_CONSTRAINED_ALPHAS``) whose ``pi`` has
        entropy closest to the target.
        """
        X_test, y_test, X_pool, y_pool = self._build_balanced_holdout(
            X_df=X_df,
            y=y,
            classes=classes,
            test_count_per_class=test_count_per_class,
        )

        holdout_size = len(y_test)
        train_count_base = int(self.train_size_multiplier * holdout_size)
        n_classes = len(classes)
        max_entropy = float(np.log(n_classes))
        m = self.min_class_count

        class_to_idx = {cls: i for i, cls in enumerate(classes)}
        pool_indices_by_class: List[np.ndarray] = []
        available_counts = np.zeros(n_classes, dtype=int)
        for i, cls in enumerate(classes):
            idx = y_pool[y_pool == cls].index.to_numpy()
            pool_indices_by_class.append(idx)
            available_counts[i] = len(idx)

        if np.any(available_counts < max(m, 1)):
            raise ValueError(
                f"Every class needs at least max(min_class_count, 1)={max(m, 1)} "
                f"objects in the training pool; available: {available_counts.tolist()}."
            )

        # Largest N for which every composition with >= m per class is feasible,
        # whichever class dominates: the dominant class needs N - (K-1)m <= min_k a_k.
        guaranteed_n = int(
            min(train_count_base, int(available_counts.min()) + (n_classes - 1) * m)
        )
        if guaranteed_n < max(2, n_classes * m):
            raise ValueError(
                f"Guaranteed training size {guaranteed_n} is too small for "
                f"{n_classes} classes with min_class_count={m}."
            )
        fixed_n = guaranteed_n if self.fixed_train_size else None
        if guaranteed_n - n_classes * m < n_classes:
            warnings.warn(
                f"Only {guaranteed_n - n_classes * m} training objects remain after "
                f"reserving min_class_count={m} per class (pools: "
                f"{available_counts.tolist()}); the curve will be nearly degenerate.",
                RuntimeWarning,
                stacklevel=3,
            )

        # Lowest normalized entropy reachable with >= m objects in every class at the
        # guaranteed size. (With a variable size, lower entropies are reachable only
        # when a class with a large pool happens to dominate, so this is the floor that
        # holds for every draw.)
        entropy_floor = (
            self._min_entropy_with_min_count(guaranteed_n, n_classes, m) / max_entropy
            if m >= 1
            else 0.0
        )
        levels = np.asarray(entropy_levels, dtype=float)
        if self.unreachable_entropy == "clip":
            effective = np.maximum(levels, entropy_floor)
        elif self.unreachable_entropy == "drop":
            effective = levels[levels >= round(entropy_floor, 6) - 1e-9]
            if effective.size == 0:
                raise ValueError(
                    f"All entropy levels are below the reachable floor {entropy_floor:.4f}."
                )
        else:
            effective = levels
        effective = np.unique(np.round(effective, 6))
        if entropy_floor > float(np.max(levels)) + 1e-9:
            warnings.warn(
                f"All requested entropy levels lie below the reachable floor "
                f"{entropy_floor:.4f} for min_class_count={m}.",
                RuntimeWarning,
                stacklevel=3,
            )

        raw_rows: List[Dict[str, object]] = []
        summary_rows: List[Dict[str, object]] = []

        for level in effective:
            target_entropy = float(level * max_entropy)
            requested = levels[np.isclose(np.maximum(levels, entropy_floor), level)] if (
                self.unreachable_entropy == "clip"
            ) else np.array([level])
            iter_acc: List[float] = []
            iter_acc_percent: List[float] = []
            entropy_realized_values: List[float] = []
            train_sizes: List[int] = []

            for iteration_idx in range(iterations):
                q, train_count = self._sample_constrained_composition(
                    k=n_classes,
                    target_entropy=target_entropy,
                    available_counts=available_counts,
                    base_train_count=train_count_base,
                    min_count=m,
                    fixed_train_count=fixed_n,
                )
                counts_for_training = m + self._allocate_counts_for_probs(
                    probs=q,
                    total_count=train_count - n_classes * m,
                    available_counts=available_counts - m,
                )

                # Only takes effect with min_class_count == 0 and fixed_train_size.
                self._ensure_two_classes(counts_for_training, available_counts)

                chosen_indices = []
                for cls_i, take_count in enumerate(counts_for_training):
                    if take_count <= 0:
                        continue
                    chosen = self._rng.choice(
                        pool_indices_by_class[cls_i], size=int(take_count), replace=False
                    )
                    chosen_indices.append(chosen)

                chosen_idx = np.concatenate(chosen_indices)
                X_train = X_pool.loc[chosen_idx]
                y_train = y_pool.loc[chosen_idx]

                y_pred = self._fit_predict(
                    X_train=X_train, y_train=y_train, X_test=X_test
                )

                acc_percent = self._accuracy_percent(y_test.to_numpy(), y_pred)
                acc = acc_percent / 100.0
                realized_probs = counts_for_training / np.sum(counts_for_training)
                realized_entropy = self._entropy(realized_probs)

                iter_acc.append(acc)
                iter_acc_percent.append(acc_percent)
                entropy_realized_values.append(realized_entropy)
                train_sizes.append(int(len(y_train)))

                row: Dict[str, object] = {
                    "dataset": dataset_name,
                    "classifier": self.classifier_name,
                    "entropy_level": float(level),
                    "requested_entropy_levels": ",".join(f"{r:g}" for r in requested),
                    "target_entropy": float(target_entropy),
                    "sampled_entropy": float(
                        self._entropy((m + (train_count - n_classes * m) * q) / train_count)
                    ),
                    "realized_entropy": float(realized_entropy),
                    "iteration": int(iteration_idx + 1),
                    "accuracy": float(acc),
                    "accuracy_percent": float(acc_percent),
                    "train_size": int(len(y_train)),
                    "holdout_size": int(holdout_size),
                }
                for cls in classes:
                    row[f"class_{cls}_train_count"] = int(
                        counts_for_training[class_to_idx[cls]]
                    )
                raw_rows.append(row)

            summary_rows.append(
                {
                    "dataset": dataset_name,
                    "classifier": self.classifier_name,
                    "entropy_level": float(level),
                    "requested_entropy_levels": ",".join(f"{r:g}" for r in requested),
                    "entropy_floor": float(entropy_floor),
                    "target_entropy": float(target_entropy),
                    "mean_realized_entropy": float(np.mean(entropy_realized_values)),
                    "std_realized_entropy": float(
                        np.std(entropy_realized_values, ddof=0)
                    ),
                    "mean_train_size": float(np.mean(train_sizes)),
                    "mean_accuracy": float(np.mean(iter_acc)),
                    "std_accuracy": float(np.std(iter_acc, ddof=0)),
                    "min_accuracy": float(np.min(iter_acc)),
                    "max_accuracy": float(np.max(iter_acc)),
                    "mean_accuracy_percent": float(np.mean(iter_acc_percent)),
                    "iterations": int(iterations),
                }
            )

        raw_df = (
            pd.DataFrame(raw_rows)
            .sort_values(by=["entropy_level", "iteration"])
            .reset_index(drop=True)
        )
        summary_df = (
            pd.DataFrame(summary_rows)
            .sort_values(by=["entropy_level"])
            .reset_index(drop=True)
        )
        return summary_df, raw_df, holdout_size

    def _sample_constrained_composition(
        self,
        k: int,
        target_entropy: float,
        available_counts: np.ndarray,
        base_train_count: int,
        min_count: int,
        fixed_train_count: Optional[int],
    ) -> Tuple[np.ndarray, int]:
        """Best-of-C ``q`` and its training size N for pi = (m + (N - K m) q) / N."""
        n_alpha = len(self._CONSTRAINED_ALPHAS)
        sizes = [
            self.entropy_candidate_count // n_alpha
            + (1 if i < self.entropy_candidate_count % n_alpha else 0)
            for i in range(n_alpha)
        ]
        q = np.vstack(
            [
                self._rng.dirichlet(np.full(k, alpha), size=size)
                for alpha, size in zip(self._CONSTRAINED_ALPHAS, sizes)
                if size > 0
            ]
        )
        q = np.clip(q, 0.0, None)
        q = q / q.sum(axis=1, keepdims=True)

        available = np.asarray(available_counts, dtype=float)
        if fixed_train_count is not None:
            n = np.full(len(q), int(fixed_train_count))
        else:
            # Feasibility: m + (N - K m) q_k <= a_k  <=>  N <= K m + (a_k - m) / q_k.
            per_class = k * min_count + (available - min_count) / np.clip(q, 1e-12, None)
            n = np.floor(np.minimum(base_train_count, per_class.min(axis=1))).astype(int)
            n = np.maximum(n, k * min_count)

        pi = (min_count + (n[:, None] - k * min_count) * q) / n[:, None]
        pi = np.clip(pi, 1e-12, 1.0)
        entropies = -(pi * np.log(pi)).sum(axis=1)
        best = int(np.argmin(np.abs(entropies - target_entropy)))
        return q[best], int(n[best])

    @staticmethod
    def _ensure_two_classes(counts: np.ndarray, available_counts: np.ndarray) -> None:
        """If only one class has training objects, move one object to another class (in place)."""
        if np.count_nonzero(counts) >= 2:
            return
        donor = int(np.argmax(counts))
        receiver_candidates = np.where(available_counts > 0)[0]
        receiver = int(receiver_candidates[0])
        if receiver == donor and len(receiver_candidates) > 1:
            receiver = int(receiver_candidates[1])
        if counts[donor] > 1 and receiver != donor:
            counts[donor] -= 1
            counts[receiver] += 1
        else:
            raise ValueError(
                "Infeasible multiclass split: fewer than 2 classes in train subset."
            )

    @staticmethod
    def _min_entropy_with_min_count(n: int, k: int, m: int) -> float:
        """Lowest entropy of a K-class count vector summing to n with every count >= m."""
        counts = np.array([n - (k - 1) * m] + [m] * (k - 1), dtype=float)
        p = counts / float(n)
        p = p[p > 0]
        return float(-np.sum(p * np.log(p)))

    def _fit_predict(
        self,
        X_train: pd.DataFrame,
        y_train: pd.Series,
        X_test: pd.DataFrame,
    ) -> np.ndarray:
        estimator = clone(self.model)

        X_train_np = X_train.to_numpy()
        X_test_np = X_test.to_numpy()

        if self.scale_features:
            scaler = StandardScaler()
            X_train_np = scaler.fit_transform(X_train_np)
            X_test_np = scaler.transform(X_test_np)

        estimator.fit(X_train_np, y_train.to_numpy())
        return estimator.predict(X_test_np)

    @staticmethod
    def _auc_from_xy(x: np.ndarray, y_percent: np.ndarray) -> Tuple[float, float]:
        if len(x) == 0 or len(y_percent) == 0:
            return 0.0, 0.0
        if len(x) != len(y_percent):
            raise ValueError("AUC computation requires matching x/y lengths.")

        if len(x) == 1:
            raw_auc = float(y_percent[0])
            return raw_auc, raw_auc / 100.0

        raw_auc = float(np.trapezoid(y_percent, x=x))
        x_span = float(np.max(x) - np.min(x))
        normalized_auc = raw_auc / (100.0 * x_span) if x_span > 0 else 0.0
        return raw_auc, normalized_auc

    @staticmethod
    def _binary_entropy_normalized(ratio: float) -> float:
        p = float(ratio)
        p = min(max(p, 1e-12), 1.0 - 1e-12)
        h = -(p * np.log(p) + (1.0 - p) * np.log(1.0 - p))
        return float(h / np.log(2.0))

    def _summary_to_binary_entropy_view(
        self, raw_df: pd.DataFrame
    ) -> Tuple[pd.DataFrame, pd.DataFrame]:
        view = raw_df.copy()
        view["entropy_level"] = view["positive_ratio"].apply(
            self._binary_entropy_normalized
        )
        view["entropy_level"] = np.round(view["entropy_level"], 4)

        grouped = (
            view.groupby("entropy_level", as_index=False)
            .agg(
                dataset=("dataset", "first"),
                classifier=("classifier", "first"),
                mean_accuracy=("accuracy", "mean"),
                std_accuracy=("accuracy", lambda x: float(np.std(x, ddof=0))),
                min_accuracy=("accuracy", "min"),
                max_accuracy=("accuracy", "max"),
                mean_accuracy_percent=("accuracy_percent", "mean"),
                iterations=("iteration", "count"),
            )
            .sort_values("entropy_level")
            .reset_index(drop=True)
        )
        return grouped, view

    def _summary_to_binary_directional_entropy_view(
        self, summary_df: pd.DataFrame
    ) -> pd.DataFrame:
        view = summary_df.copy()
        view["entropy_level"] = view["positive_ratio"].apply(
            self._binary_entropy_normalized
        )

        # Preserve direction: minority branch in [0, 1], majority branch in (1, 2].
        view["entropy_directional"] = np.where(
            view["positive_ratio"] <= 0.5,
            view["entropy_level"],
            2.0 - view["entropy_level"],
        )
        view["entropy_directional"] = np.round(view["entropy_directional"], 6)

        return view.sort_values("entropy_directional").reset_index(drop=True)

    def _binary_entropy_levels_to_ratios(
        self,
        entropy_levels: np.ndarray,
        include_symmetric: bool = True,
    ) -> np.ndarray:
        ratio_grid = np.linspace(1e-4, 0.5, 5000)
        entropy_grid = np.array(
            [self._binary_entropy_normalized(r) for r in ratio_grid], dtype=float
        )

        mapped = []
        for level in entropy_levels:
            idx = int(np.argmin(np.abs(entropy_grid - float(level))))
            r = float(ratio_grid[idx])
            mapped.append(r)
            if include_symmetric and not np.isclose(r, 0.5):
                mapped.append(1.0 - r)

        mapped_arr = np.unique(np.round(np.array(mapped, dtype=float), 6))
        mapped_arr = mapped_arr[(mapped_arr > 0.0) & (mapped_arr < 1.0)]
        if mapped_arr.size == 0:
            raise ValueError(
                "Could not map entropy levels to valid binary class ratios."
            )
        return np.sort(mapped_arr)

    @staticmethod
    def _validate_levels(
        levels: Iterable[float],
        level_name: str,
        include_one: bool = False,
    ) -> np.ndarray:
        arr = np.array(list(levels), dtype=float)
        if arr.size == 0:
            raise ValueError(f"`{level_name}` list cannot be empty.")

        if include_one:
            invalid = np.any(arr <= 0.0) or np.any(arr > 1.0)
            if invalid:
                raise ValueError(f"Each {level_name} must satisfy 0 < level <= 1.")
        else:
            invalid = np.any(arr <= 0.0) or np.any(arr >= 1.0)
            if invalid:
                raise ValueError(f"Each {level_name} must satisfy 0 < level < 1.")

        arr = np.unique(np.round(arr, 6))
        return np.sort(arr)

    @staticmethod
    def _load_data(
        dataset: DataSource,
        csv_sep: str,
        table_sep: str,
        header: Optional[int],
    ) -> pd.DataFrame:
        if isinstance(dataset, pd.DataFrame):
            # Rows are selected by index label, so labels must be unique; a duplicated
            # index (e.g. pd.concat without ignore_index) would silently pull in extra
            # rows. A unique index is left as it is.
            if not dataset.index.is_unique:
                warnings.warn(
                    "DataFrame index is not unique; it was reset to a RangeIndex "
                    "(rows are selected by index label).",
                    UserWarning,
                    stacklevel=3,
                )
                return dataset.reset_index(drop=True)
            return dataset.copy()

        if not isinstance(dataset, str):
            raise TypeError("`dataset` must be a pandas DataFrame or string path/URL.")

        if dataset.startswith("http://") or dataset.startswith("https://"):
            return pd.read_table(dataset, header=header, sep=table_sep)

        if not os.path.exists(dataset):
            raise FileNotFoundError(f"Dataset not found: {dataset}")

        lower = dataset.lower()
        if lower.endswith(".csv"):
            return pd.read_csv(dataset, header=header, sep=csv_sep, index_col=False)
        return pd.read_table(dataset, header=header, sep=table_sep)

    @staticmethod
    def _extract_xy(
        data: pd.DataFrame, label_column: int
    ) -> Tuple[pd.DataFrame, pd.Series]:
        if data.shape[1] < 2:
            raise ValueError(
                "Dataset must have at least one feature column and one target column."
            )

        if label_column < 0:
            label_column = data.shape[1] + label_column

        if label_column < 0 or label_column >= data.shape[1]:
            raise IndexError(
                f"`label_column` out of range. Got {label_column}, dataset has {data.shape[1]} columns."
            )

        y = data.iloc[:, label_column]
        X = data.drop(columns=data.columns[label_column])
        return X, y

    @staticmethod
    def _resolve_classes(y: pd.Series) -> Tuple[np.ndarray, np.ndarray]:
        classes, counts = np.unique(y.to_numpy(), return_counts=True)
        if len(classes) < 2:
            raise ValueError("BAC analysis requires at least two target classes.")
        return classes, counts

    def _build_balanced_holdout(
        self,
        X_df: pd.DataFrame,
        y: pd.Series,
        classes: np.ndarray,
        test_count_per_class: int,
    ) -> Tuple[pd.DataFrame, pd.Series, pd.DataFrame, pd.Series]:
        all_test_idx: List[np.ndarray] = []

        for cls in classes:
            cls_idx = y[y == cls].index.to_numpy()
            if len(cls_idx) < test_count_per_class:
                raise ValueError(
                    f"Not enough samples for class '{cls}' to build holdout. "
                    f"Required {test_count_per_class}, found {len(cls_idx)}."
                )
            selected = self._rng.choice(
                cls_idx, size=test_count_per_class, replace=False
            )
            all_test_idx.append(selected)

        test_idx = np.concatenate(all_test_idx)
        pool_idx = np.setdiff1d(y.index.to_numpy(), test_idx, assume_unique=False)

        X_test = X_df.loc[test_idx]
        y_test = y.loc[test_idx]
        X_pool = X_df.loc[pool_idx]
        y_pool = y.loc[pool_idx]
        return X_test, y_test, X_pool, y_pool

    def _sample_prob_vector_with_target_entropy(
        self,
        k: int,
        target_entropy: float,
    ) -> Tuple[np.ndarray, float]:
        candidates = self._rng.dirichlet(np.ones(k), size=self.entropy_candidate_count)
        entropies = np.apply_along_axis(self._entropy, 1, candidates)
        best_idx = int(np.argmin(np.abs(entropies - target_entropy)))
        return candidates[best_idx], float(entropies[best_idx])

    @staticmethod
    def _entropy(probs: np.ndarray) -> float:
        probs = np.asarray(probs, dtype=float)
        probs = np.clip(probs, 1e-12, 1.0)
        probs = probs / np.sum(probs)
        return float(-np.sum(probs * np.log(probs)))

    @staticmethod
    def _feasible_train_count_for_probs(
        probs: np.ndarray,
        available_counts: np.ndarray,
        base_train_count: int,
    ) -> int:
        probs = np.asarray(probs, dtype=float)
        available = np.asarray(available_counts, dtype=int)

        denom = np.clip(probs, 1e-12, 1.0)
        max_per_class = np.floor(available / denom).astype(int)
        feasible = int(min(base_train_count, int(np.min(max_per_class))))
        return max(feasible, 0)

    def _allocate_counts_for_probs(
        self,
        probs: np.ndarray,
        total_count: int,
        available_counts: np.ndarray,
    ) -> np.ndarray:
        probs = np.asarray(probs, dtype=float)
        available = np.asarray(available_counts, dtype=int)

        raw = probs * float(total_count)
        counts = np.floor(raw).astype(int)
        counts = np.minimum(counts, available)

        assigned = int(np.sum(counts))
        if assigned > total_count:
            raise ValueError(
                "Internal allocation error: assigned count exceeds requested total."
            )

        # Fill remaining counts by largest fractional parts while respecting availability.
        fractional = raw - np.floor(raw)
        order = np.argsort(-fractional)

        while assigned < total_count:
            placed = False
            for idx in order:
                if counts[idx] < available[idx]:
                    counts[idx] += 1
                    assigned += 1
                    placed = True
                    if assigned == total_count:
                        break
            if not placed:
                break

        if assigned != total_count:
            raise ValueError(
                "Could not allocate requested multiclass training counts under availability constraints."
            )

        return counts

    @staticmethod
    def _accuracy_percent(y_true: np.ndarray, y_pred: np.ndarray) -> float:
        y_true = np.asarray(y_true)
        y_pred = np.asarray(y_pred)
        if y_true.size == 0:
            return 0.0
        return float(np.mean(y_true == y_pred) * 100.0)
