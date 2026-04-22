# `train.py` Snapshot

Created on 2026-03-23.

This snapshot stores the current `train.py` version after adding cross-validation.

```python
"""
Editable experiment file for PCOS EBM autoresearch.

Keep the model family as ExplainableBoostingClassifier.
"""

from __future__ import annotations

import numpy as np
from interpret.glassbox import ExplainableBoostingClassifier
from sklearn.model_selection import StratifiedKFold, train_test_split

from prepare import (
    PRIMARY_METRIC,
    TARGET_ACCURACY,
    DatasetSplits,
    Metrics,
    SplitData,
    append_features,
    drop_features,
    load_or_prepare_splits,
    metric_summary,
    summarize_dataset,
)

# ---------------------------------------------------------------------------
# Experiment knobs
# ---------------------------------------------------------------------------

SEED = 42
CV_FOLDS = 5
INNER_VAL_RATIO = 0.15

EBM_CONFIG = {
    "random_state": SEED,
    "learning_rate": 0.02,
    "max_bins": 64,
    "max_leaves": 6,
    "min_samples_leaf": 4,
    "max_rounds": 40000,
    "interactions": 0,
    "outer_bags": 150,
    "inner_bags": 15,
    "validation_size": 0.15,
    "n_jobs": -1,
}

# Keep a larger feature budget to capture complex clinical relationships
TOP_K_FEATURES = 20

# explicit drops (none by default)
DROP_FEATURES: list[str] = [
    "Waist_minus_Hip",
    "BMI_x_Age",
    "Age_centered",
    "RBS_abnormal_flag",
    "TSH_abnormal_flag",
    "Ovarian_asymmetry",
    "LH_over_FSH_indicator",
]

# Whitelist of clinically important features to never drop (original names + new derived names)
WHITELIST = {
    "AMH(ng/mL)",
    "LH(mIU/mL)",
    "FSH(mIU/mL)",
    "Follicle No. (L)",
    "Follicle No. (R)",
    "Follicle_Total",
    "AMH_log",
    "LH_over_FSH_ratio",
    "Ovarian_Activity_Proxy",
    "Follicle_AMH_interaction",
    "LH_Follicle_interaction",
}

# ---------------------------------------------------------------------------
# Feature engineering
# ---------------------------------------------------------------------------


def _rank_array(arr: np.ndarray) -> np.ndarray:
    """Return a simple rank transform (dense ranks starting at 0) for 1D array.

    NaNs are preserved as np.nan. Implemented with numpy only so no new deps.
    """
    out = np.full(len(arr), np.nan, dtype=float)
    valid = ~np.isnan(arr)
    if valid.sum() == 0:
        return out
    vals = arr[valid]
    # argsort (stable) then invert permutation to get ranks
    order = np.argsort(vals, kind="mergesort")
    ranks = np.empty(len(vals), dtype=float)
    ranks[order] = np.arange(len(vals), dtype=float)
    out[valid] = ranks
    return out


def build_split(split, feature_names):
    return split


def build_features(splits: DatasetSplits) -> DatasetSplits:
    train = splits.train
    val = splits.val
    test = splits.test

    # Compute train age median once before building derived features for all splits
    train_age_median = float(np.nanmedian(train.column("Age (yrs)")))

    # Clinically meaningful derived features that keep the model interpretable.
    def derived_features(split, age_median):
        lh = split.column("LH(mIU/mL)")
        fsh = split.column("FSH(mIU/mL)")
        left_follicles = split.column("Follicle No. (L)")
        right_follicles = split.column("Follicle No. (R)")
        waist = split.column("Waist(inch)")
        hip = split.column("Hip(inch)")
        bmi = split.column("BMI")
        weight = split.column("Weight (Kg)")
        age = split.column("Age (yrs)")
        amh = split.column("AMH(ng/mL)")
        tsh = split.column("TSH (mIU/L)")
        rbs = split.column("RBS(mg/dl)")
        avg_fsize_l = split.column("Avg. F size (L) (mm)")
        avg_fsize_r = split.column("Avg. F size (R) (mm)")
        height_cm = split.column("Height(Cm)")

        # safe computations
        with np.errstate(divide="ignore", invalid="ignore"):
            lh_fsh_ratio = np.where(fsh == 0, 0.0, lh / fsh)
            waist_hip = np.where(hip == 0, 0.0, waist / (hip))

        follicle_total = left_follicles + right_follicles
        follicle_diff = np.abs(left_follicles - right_follicles)

        # AMH log and high-AMH flag (threshold around 4 ng/mL as a common clinical cutoff)
        with np.errstate(divide="ignore", invalid="ignore"):
            amh_safe = np.where(np.isnan(amh), np.nan, amh)
            amh_log = np.where(np.isnan(amh_safe), np.nan, np.log1p(np.maximum(amh_safe, 0)))
            amh_high = np.where(np.isnan(amh_safe), np.nan, (amh_safe > 4.0).astype(float))

        # TSH abnormal flag (commonly considered abnormal outside ~0.4 - 4.0 mIU/L)
        tsh_flag = np.where(np.isnan(tsh), np.nan, ((tsh < 0.4) | (tsh > 4.0)).astype(float))

        # RBS abnormal flag (simple threshold for non-fasting screen)
        rbs_flag = np.where(np.isnan(rbs), np.nan, (rbs >= 140).astype(float))

        # Follicle density normalized by age (simple, interpretable)
        follicle_density = np.where(np.isnan(age) | np.isnan(follicle_total), np.nan, follicle_total / (age + 1.0))

        # average follicle size mean
        avg_fsize_mean = np.where(np.isnan(avg_fsize_l) & np.isnan(avg_fsize_r), np.nan,
                                  np.nanmean(np.vstack([avg_fsize_l, avg_fsize_r]), axis=0))

        # ovarian asymmetry indicator
        ovarian_asym = np.where(np.isnan(follicle_diff), np.nan, (follicle_diff > 2).astype(float))

        # a simple anthropometric interaction
        waist_minus_hip = waist - hip
        bmi_x_age = bmi * age

        # Additional interpretable transforms added in this experiment:
        # waist in cm and waist-to-height ratio (consistent units); height in cm may be zero/missing
        waist_cm = np.where(np.isnan(waist), np.nan, waist * 2.54)
        waist_height_ratio = np.where(np.isnan(waist_cm) | np.isnan(height_cm) | (height_cm == 0), np.nan,
                                      waist_cm / height_cm)

        # follicle density per mean follicle size (helps account for both number and mean size)
        with np.errstate(divide="ignore", invalid="ignore"):
            follicle_density_per_size = np.where(np.isnan(avg_fsize_mean) | np.isnan(follicle_total), np.nan,
                                                 follicle_total / (avg_fsize_mean + 1e-6))

        # LH/FSH high-imbalance flag (clinically interpretable threshold)
        lh_fsh_flag = np.where(np.isnan(lh_fsh_ratio), np.nan, (lh_fsh_ratio > 2.0).astype(float))

        # centered age using training split median for consistency across all splits
        age_centered = np.where(np.isnan(age), np.nan, age - age_median)

        # New explicit product-derived features to give the model easy access to interactions
        with np.errstate(divide="ignore", invalid="ignore"):
            lh_amh_product = np.where(np.isnan(lh) | np.isnan(amh), np.nan, lh * amh)
            bmi_scaled_whr = np.where(np.isnan(bmi) | np.isnan(waist_hip), np.nan, bmi * waist_hip)

        # Advanced clinical feature engineering for complex PCOS relationships
        # Metabolic Score: combines BMI and random blood sugar to capture metabolic stress
        with np.errstate(divide="ignore", invalid="ignore"):
            metabolic_score = np.where(np.isnan(bmi) | np.isnan(rbs), np.nan, (bmi * rbs) / 100.0)

        # Ovarian Activity Proxy: combines follicle count and size to gauge ovarian function
        with np.errstate(divide="ignore", invalid="ignore"):
            ovarian_activity_proxy = np.where(np.isnan(follicle_total) | np.isnan(avg_fsize_mean), np.nan,
                                             follicle_total * avg_fsize_mean)

        # Hormonal Composite: captures the three-hormone interaction central to PCOS diagnosis
        with np.errstate(divide="ignore", invalid="ignore"):
            hormonal_composite = np.where(np.isnan(lh) | np.isnan(amh), np.nan,
                                         (lh * amh) / np.where(np.isnan(fsh) | (fsh == 0), 1e-6, fsh))

        # Central Adiposity Index: waist-to-height ratio adjusted by BMI for metabolic risk
        with np.errstate(divide="ignore", invalid="ignore"):
            central_adiposity_index = np.where(np.isnan(waist_cm) | np.isnan(height_cm) | np.isnan(bmi) | (height_cm == 0),
                                              np.nan, (waist_cm / height_cm) * bmi)

        return [
            ("LH_minus_FSH", lh - fsh),
            ("LH_over_FSH_ratio", lh_fsh_ratio),
            ("LH_over_FSH_indicator", (lh > fsh).astype(float)),
            ("LH_over_FSH_high_flag", lh_fsh_flag),
            ("Follicle_Total", follicle_total),
            ("Follicle_Diff", follicle_diff),
            ("Follicle_Density_by_Age", follicle_density),
            ("Follicle_Density_per_Size", follicle_density_per_size),
            ("Avg_Follicle_Size", avg_fsize_mean),
            ("Waist_Hip_safe", waist_hip),
            ("Waist_minus_Hip", waist_minus_hip),
            ("Waist_cm", waist_cm),
            ("Waist_to_Height", waist_height_ratio),
            ("BMI_x_Age", bmi_x_age),
            ("AMH_log", amh_log),
            ("AMH_high_flag", amh_high),
            ("TSH_abnormal_flag", tsh_flag),
            ("RBS_abnormal_flag", rbs_flag),
            ("Ovarian_asymmetry", ovarian_asym),
            ("Age_centered", age_centered),
            # explicit interactions appended
            ("LH_AMH_product", lh_amh_product),
            ("BMI_scaled_WHR", bmi_scaled_whr),
            # advanced clinical features for enhanced PCOS detection
            ("Metabolic_Score", metabolic_score),
            ("Ovarian_Activity_Proxy", ovarian_activity_proxy),
            ("Hormonal_Composite", hormonal_composite),
            ("Central_Adiposity_Index", central_adiposity_index),
            # new interaction features
            ("FSH_AMH_ratio", np.where(np.isnan(amh) | (amh == 0), np.nan, fsh / (amh + 1e-6))),
            ("Follicle_AMH_interaction", np.where(np.isnan(follicle_total) | np.isnan(amh), np.nan, follicle_total * amh)),
            ("LH_Follicle_interaction", np.where(np.isnan(lh) | np.isnan(follicle_total), np.nan, lh * follicle_total)),
            ("AMH_squared", np.where(np.isnan(amh), np.nan, amh ** 2)),
            ("Follicle_LH_AMH_triple", np.where(
                np.isnan(follicle_total) | np.isnan(lh) | np.isnan(amh),
                np.nan, follicle_total * lh * amh)),
        ]

    # Append derived features to each split
    train = append_features(train, derived_features(train, train_age_median))
    val = append_features(val, derived_features(val, train_age_median))
    test = append_features(test, derived_features(test, train_age_median))

    # Optionally drop explicitly noisy features (kept empty by default)
    train = drop_features(train, DROP_FEATURES)
    val = drop_features(val, DROP_FEATURES)
    test = drop_features(test, DROP_FEATURES)

    # Training-only univariate feature selection using Spearman-style (rank) correlation
    feature_names = list(train.feature_names)
    X_train = np.asarray(train.X)
    y_train = np.asarray(train.y).ravel()

    # rank-transform y once
    y_rank = _rank_array(y_train)

    scores = []
    for i, name in enumerate(feature_names):
        col = X_train[:, i]
        # if constant column, score is 0
        if np.nanstd(col) == 0 or np.nanstd(y_rank) == 0:
            scores.append((name, 0.0))
            continue
        # compute ranks handling NaNs
        col_rank = _rank_array(col)
        valid = ~np.isnan(col_rank) & ~np.isnan(y_rank)
        if valid.sum() < 2:
            scores.append((name, 0.0))
            continue
        corr = np.corrcoef(col_rank[valid], y_rank[valid])[0, 1]
        if np.isnan(corr):
            corr = 0.0
        scores.append((name, float(abs(corr))))

    # sort by absolute Spearman-style correlation desc and pick top_k
    scores_sorted = sorted(scores, key=lambda t: t[1], reverse=True)
    top_k = min(TOP_K_FEATURES, len(scores_sorted))
    top_features = {name for name, _ in scores_sorted[:top_k]}

    # ensure whitelist features are retained if present
    available_whitelist = {f for f in WHITELIST if f in feature_names}
    top_features = top_features.union(available_whitelist)

    # Determine features to drop
    to_drop = [name for name in feature_names if name not in top_features]

    # Apply the same drops to all splits
    train = drop_features(train, to_drop)
    val = drop_features(val, to_drop)
    test = drop_features(test, to_drop)

    return DatasetSplits(train=train, val=val, test=test)


# ---------------------------------------------------------------------------
# Training and evaluation
# ---------------------------------------------------------------------------


def build_model() -> ExplainableBoostingClassifier:
    return ExplainableBoostingClassifier(**EBM_CONFIG)


def select_best_threshold(y_true: np.ndarray, positive_proba: np.ndarray) -> tuple[float, float]:
    best_t, best_acc = 0.5, 0.0
    for t in np.arange(0.15, 0.71, 0.005):
        acc = float(((positive_proba >= t) == y_true).mean())
        if acc > best_acc:
            best_acc, best_t = acc, t
    return best_t, best_acc


def evaluate_model(model: ExplainableBoostingClassifier, splits: DatasetSplits) -> tuple[Metrics, Metrics, float]:
    val_proba = model.predict_proba(splits.val.X)[:, 1]
    test_proba = model.predict_proba(splits.test.X)[:, 1]

    best_t, _ = select_best_threshold(splits.val.y, val_proba)

    val_metrics = metric_summary(splits.val.y, val_proba, threshold=best_t)
    test_metrics = metric_summary(splits.test.y, test_proba, threshold=best_t)
    return val_metrics, test_metrics, best_t


def slice_split(split: SplitData, indices: np.ndarray) -> SplitData:
    return SplitData(
        X=split.X[indices].copy(),
        y=split.y[indices].copy(),
        feature_names=split.feature_names,
        row_ids=split.row_ids[indices].copy(),
    )


def combine_splits(*parts: SplitData) -> SplitData:
    if not parts:
        raise ValueError("At least one split is required")
    feature_names = parts[0].feature_names
    return SplitData(
        X=np.vstack([part.X for part in parts]),
        y=np.concatenate([part.y for part in parts]),
        feature_names=feature_names,
        row_ids=np.concatenate([part.row_ids for part in parts]),
    )


def cross_validate_model(splits: DatasetSplits) -> tuple[list[Metrics], list[float]]:
    development = combine_splits(splits.train, splits.val)
    splitter = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=SEED)

    fold_metrics: list[Metrics] = []
    fold_thresholds: list[float] = []

    for fold_idx, (outer_train_idx, outer_val_idx) in enumerate(
        splitter.split(development.X, development.y),
        start=1,
    ):
        outer_train = slice_split(development, outer_train_idx)
        outer_val = slice_split(development, outer_val_idx)

        inner_train_idx, inner_val_idx = train_test_split(
            np.arange(outer_train.X.shape[0]),
            test_size=INNER_VAL_RATIO,
            random_state=SEED + fold_idx,
            stratify=outer_train.y,
        )

        inner_train = slice_split(outer_train, inner_train_idx)
        inner_val = slice_split(outer_train, inner_val_idx)

        tuning_splits = build_features(
            DatasetSplits(train=inner_train, val=inner_val, test=outer_val)
        )
        tuning_model = build_model()
        tuning_model.fit(tuning_splits.train.X, tuning_splits.train.y)
        tuning_val_proba = tuning_model.predict_proba(tuning_splits.val.X)[:, 1]
        best_t, _ = select_best_threshold(tuning_splits.val.y, tuning_val_proba)

        outer_splits = build_features(
            DatasetSplits(train=outer_train, val=outer_val, test=outer_val)
        )
        outer_model = build_model()
        outer_model.fit(outer_splits.train.X, outer_splits.train.y)
        outer_val_proba = outer_model.predict_proba(outer_splits.val.X)[:, 1]
        outer_metrics = metric_summary(outer_splits.val.y, outer_val_proba, threshold=best_t)

        fold_thresholds.append(best_t)
        fold_metrics.append(outer_metrics)

    return fold_metrics, fold_thresholds


def main() -> None:
    splits = load_or_prepare_splits()
    summary = summarize_dataset(splits)
    cv_metrics, cv_thresholds = cross_validate_model(splits)
    splits = build_features(splits)
    model = build_model()
    model.fit(splits.train.X, splits.train.y)

    val_metrics, test_metrics, best_t = evaluate_model(model, splits)
    interaction_count = getattr(model, "interactions_", [])
    cv_accuracies = np.asarray([metric.accuracy for metric in cv_metrics], dtype=float)
    cv_balanced = np.asarray([metric.balanced_accuracy for metric in cv_metrics], dtype=float)
    cv_f1 = np.asarray([metric.f1 for metric in cv_metrics], dtype=float)
    cv_roc_auc = np.asarray([metric.roc_auc for metric in cv_metrics], dtype=float)
    cv_thresholds_array = np.asarray(cv_thresholds, dtype=float)

    print("---")
    print(f"cv_scheme:              stratified_{CV_FOLDS}_fold_nested_threshold")
    print(f"cv_rows:                {splits.train.X.shape[0] + splits.val.X.shape[0]}")
    print(f"cv_accuracy_mean:       {cv_accuracies.mean():.6f}")
    print(f"cv_accuracy_std:        {cv_accuracies.std(ddof=1):.6f}")
    print(f"cv_balanced_acc_mean:   {cv_balanced.mean():.6f}")
    print(f"cv_f1_mean:             {cv_f1.mean():.6f}")
    print(f"cv_roc_auc_mean:        {cv_roc_auc.mean():.6f}")
    print(f"cv_threshold_mean:      {cv_thresholds_array.mean():.6f}")
    for fold_idx, (metric, threshold) in enumerate(zip(cv_metrics, cv_thresholds), start=1):
        print(f"cv_fold_{fold_idx}_threshold:  {threshold:.3f}")
        print(f"cv_fold_{fold_idx}_accuracy:   {metric.accuracy:.6f}")
    print(f"best_threshold:         {best_t:.2f}")
    print(f"primary_metric:         {PRIMARY_METRIC}")
    print(f"target_accuracy:        {TARGET_ACCURACY:.3f}")
    print(f"val_accuracy:           {val_metrics.accuracy:.6f}")
    print(f"val_balanced_accuracy:  {val_metrics.balanced_accuracy:.6f}")
    print(f"val_f1:                 {val_metrics.f1:.6f}")
    print(f"val_roc_auc:            {val_metrics.roc_auc:.6f}")
    print(f"test_accuracy:          {test_metrics.accuracy:.6f}")
    print(f"test_balanced_accuracy: {test_metrics.balanced_accuracy:.6f}")
    print(f"test_f1:                {test_metrics.f1:.6f}")
    print(f"test_roc_auc:           {test_metrics.roc_auc:.6f}")
    print(f"feature_count:          {len(splits.train.feature_names)}")
    print(f"train_rows:             {summary['train_rows']}")
    print(f"val_rows:               {summary['val_rows']}")
    print(f"test_rows:              {summary['test_rows']}")
    print(f"ebm_interactions:       {len(interaction_count)}")


if __name__ == "__main__":
    main()
```
