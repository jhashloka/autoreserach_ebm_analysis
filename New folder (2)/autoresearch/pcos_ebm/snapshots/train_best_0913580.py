"""
Editable experiment file for PCOS EBM autoresearch.

Keep the model family as ExplainableBoostingClassifier.
"""

from __future__ import annotations

import numpy as np
from interpret.glassbox import ExplainableBoostingClassifier

from prepare import (
    PRIMARY_METRIC,
    TARGET_ACCURACY,
    DatasetSplits,
    Metrics,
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

# Increased EBM capacity and ensembling modestly while keeping interpretability
EBM_CONFIG = {
    "random_state": SEED,
    "learning_rate": 0.06,
    "max_bins": 128,
    "max_leaves": 7,
    "min_samples_leaf": 2,
    "max_rounds": 5000,
    "interactions": 16,
    "outer_bags": 60,
    "inner_bags": 5,
    "validation_size": 0.15,
    "n_jobs": 1,
}

# Keep a slightly larger feature budget after adding derived features
TOP_K_FEATURES = 24

# explicit drops (none by default)
DROP_FEATURES: list[str] = []

# Whitelist of clinically important features to never drop (original names)
WHITELIST = {
    "AMH(ng/mL)",
    "LH(mIU/mL)",
    "FSH(mIU/mL)",
    "Follicle No. (L)",
    "Follicle No. (R)",
    "Waist:Hip Ratio",
    "BMI",
    "Age (yrs)",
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

    # Clinically meaningful derived features that keep the model interpretable.
    def derived_features(split):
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

        return [
            ("LH_minus_FSH", lh - fsh),
            ("LH_over_FSH_ratio", lh_fsh_ratio),
            ("LH_over_FSH_indicator", (lh > fsh).astype(float)),
            ("Follicle_Total", follicle_total),
            ("Follicle_Diff", follicle_diff),
            ("Follicle_Density_by_Age", follicle_density),
            ("Avg_Follicle_Size", avg_fsize_mean),
            ("Waist_Hip_safe", waist_hip),
            ("Waist_minus_Hip", waist_minus_hip),
            ("BMI_x_Age", bmi_x_age),
            ("AMH_log", amh_log),
            ("AMH_high_flag", amh_high),
            ("TSH_abnormal_flag", tsh_flag),
            ("RBS_abnormal_flag", rbs_flag),
            ("Ovarian_asymmetry", ovarian_asym),
        ]

    # Append derived features to each split
    train = append_features(train, derived_features(train))
    val = append_features(val, derived_features(val))
    test = append_features(test, derived_features(test))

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


def evaluate_model(model: ExplainableBoostingClassifier, splits: DatasetSplits) -> tuple[Metrics, Metrics]:
    val_proba = model.predict_proba(splits.val.X)[:, 1]
    test_proba = model.predict_proba(splits.test.X)[:, 1]

    val_metrics = metric_summary(splits.val.y, val_proba, threshold=0.5)
    test_metrics = metric_summary(splits.test.y, test_proba, threshold=0.5)
    return val_metrics, test_metrics


def main() -> None:
    splits = load_or_prepare_splits()
    summary = summarize_dataset(splits)
    splits = build_features(splits)
    model = build_model()
    model.fit(splits.train.X, splits.train.y)

    val_metrics, test_metrics = evaluate_model(model, splits)
    interaction_count = getattr(model, "interactions_", [])

    print("---")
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
