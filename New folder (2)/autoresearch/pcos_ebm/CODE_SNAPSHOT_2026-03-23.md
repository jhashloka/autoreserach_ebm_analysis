# Code Snapshot

Created on 2026-03-23.

Note: there is no `training.py` in this folder. This snapshot includes `train.py` and `training.ipynb`.

## `train.py`

```python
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


def evaluate_model(model: ExplainableBoostingClassifier, splits: DatasetSplits) -> tuple[Metrics, Metrics]:
    val_proba = model.predict_proba(splits.val.X)[:, 1]
    test_proba = model.predict_proba(splits.test.X)[:, 1]

    best_t, best_acc = 0.5, 0.0
    for t in np.arange(0.15, 0.71, 0.005):
        acc = float(((val_proba >= t) == splits.val.y).mean())
        if acc > best_acc:
            best_acc, best_t = acc, t

    print(f"best_threshold: {best_t:.2f}")

    val_metrics = metric_summary(splits.val.y, val_proba, threshold=best_t)
    test_metrics = metric_summary(splits.test.y, test_proba, threshold=best_t)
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
```

## `training.ipynb`

```json
{
 "cells": [
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "# PCOS EBM Training Notebook\n",
    "\n",
    "This notebook reproduces the **same logic** as the best-performing `train.py` run, but in a more step-by-step and easy-to-read format.\n",
    "\n",
    "It keeps:\n",
    "- the same fixed dataset split from `prepare.py`\n",
    "- the same feature engineering\n",
    "- the same feature selection logic\n",
    "- the same EBM hyperparameters\n",
    "\n",
    "So if you run this notebook in the same environment, it should reproduce the same best result."
   ]
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "metadata": {},
   "outputs": [],
   "source": [
    "import numpy as np\n",
    "from interpret.glassbox import ExplainableBoostingClassifier\n",
    "\n",
    "from prepare import (\n",
    "    PRIMARY_METRIC,\n",
    "    TARGET_ACCURACY,\n",
    "    DatasetSplits,\n",
    "    Metrics,\n",
    "    append_features,\n",
    "    drop_features,\n",
    "    load_or_prepare_splits,\n",
    "    metric_summary,\n",
    "    summarize_dataset,\n",
    ")"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "## 1. Best EBM Configuration\n",
    "\n",
    "These are the exact hyperparameters used by the recovered best run."
   ]
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "metadata": {},
   "outputs": [],
   "source": [
    "SEED = 42\n",
    "\n",
    "EBM_CONFIG = {\n",
    "    \"random_state\": SEED,\n",
    "    \"learning_rate\": 0.06,\n",
    "    \"max_bins\": 128,\n",
    "    \"max_leaves\": 7,\n",
    "    \"min_samples_leaf\": 2,\n",
    "    \"max_rounds\": 5000,\n",
    "    \"interactions\": 16,\n",
    "    \"outer_bags\": 60,\n",
    "    \"inner_bags\": 5,\n",
    "    \"validation_size\": 0.15,\n",
    "    \"n_jobs\": 1,\n",
    "}\n",
    "\n",
    "TOP_K_FEATURES = 24\n",
    "\n",
    "WHITELIST = {\n",
    "    \"AMH(ng/mL)\",\n",
    "    \"LH(mIU/mL)\",\n",
    "    \"FSH(mIU/mL)\",\n",
    "    \"Follicle No. (L)\",\n",
    "    \"Follicle No. (R)\",\n",
    "    \"Waist:Hip Ratio\",\n",
    "    \"BMI\",\n",
    "    \"Age (yrs)\",\n",
    "}\n",
    "\n",
    "DROP_FEATURES = []"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "## 2. Helper Functions\n",
    "\n",
    "We use a simple rank transform so that feature selection behaves like a Spearman-style correlation filter.\n",
    "This is exactly the same idea used in the winning `train.py`."
   ]
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "metadata": {},
   "outputs": [],
   "source": [
    "def rank_array(arr: np.ndarray) -> np.ndarray:\n",
    "    \"\"\"Return a simple rank transform for a 1D array.\n",
    "\n",
    "    NaN values are preserved as NaN.\n",
    "    \"\"\"\n",
    "    out = np.full(len(arr), np.nan, dtype=float)\n",
    "    valid = ~np.isnan(arr)\n",
    "    if valid.sum() == 0:\n",
    "        return out\n",
    "\n",
    "    values = arr[valid]\n",
    "    order = np.argsort(values, kind=\"mergesort\")\n",
    "    ranks = np.empty(len(values), dtype=float)\n",
    "    ranks[order] = np.arange(len(values), dtype=float)\n",
    "    out[valid] = ranks\n",
    "    return out\n",
    "\n",
    "\n",
    "def build_features(splits: DatasetSplits) -> DatasetSplits:\n",
    "    \"\"\"Apply the exact same feature engineering and feature selection used by the best run.\"\"\"\n",
    "    train = splits.train\n",
    "    val = splits.val\n",
    "    test = splits.test\n",
    "\n",
    "    def derived_features(split):\n",
    "        lh = split.column(\"LH(mIU/mL)\")\n",
    "        fsh = split.column(\"FSH(mIU/mL)\")\n",
    "        left_follicles = split.column(\"Follicle No. (L)\")\n",
    "        right_follicles = split.column(\"Follicle No. (R)\")\n",
    "        waist = split.column(\"Waist(inch)\")\n",
    "        hip = split.column(\"Hip(inch)\")\n",
    "        bmi = split.column(\"BMI\")\n",
    "        age = split.column(\"Age (yrs)\")\n",
    "        amh = split.column(\"AMH(ng/mL)\")\n",
    "        tsh = split.column(\"TSH (mIU/L)\")\n",
    "        rbs = split.column(\"RBS(mg/dl)\")\n",
    "        avg_fsize_l = split.column(\"Avg. F size (L) (mm)\")\n",
    "        avg_fsize_r = split.column(\"Avg. F size (R) (mm)\")\n",
    "\n",
    "        with np.errstate(divide=\"ignore\", invalid=\"ignore\"):\n",
    "            lh_fsh_ratio = np.where(fsh == 0, 0.0, lh / fsh)\n",
    "            waist_hip = np.where(hip == 0, 0.0, waist / hip)\n",
    "\n",
    "        follicle_total = left_follicles + right_follicles\n",
    "        follicle_diff = np.abs(left_follicles - right_follicles)\n",
    "\n",
    "        with np.errstate(divide=\"ignore\", invalid=\"ignore\"):\n",
    "            amh_safe = np.where(np.isnan(amh), np.nan, amh)\n",
    "            amh_log = np.where(np.isnan(amh_safe), np.nan, np.log1p(np.maximum(amh_safe, 0)))\n",
    "            amh_high = np.where(np.isnan(amh_safe), np.nan, (amh_safe > 4.0).astype(float))\n",
    "\n",
    "        tsh_flag = np.where(np.isnan(tsh), np.nan, ((tsh < 0.4) | (tsh > 4.0)).astype(float))\n",
    "        rbs_flag = np.where(np.isnan(rbs), np.nan, (rbs >= 140).astype(float))\n",
    "        follicle_density = np.where(np.isnan(age) | np.isnan(follicle_total), np.nan, follicle_total / (age + 1.0))\n",
    "\n",
    "        avg_fsize_mean = np.where(\n",
    "            np.isnan(avg_fsize_l) & np.isnan(avg_fsize_r),\n",
    "            np.nan,\n",
    "            np.nanmean(np.vstack([avg_fsize_l, avg_fsize_r]), axis=0),\n",
    "        )\n",
    "\n",
    "        ovarian_asym = np.where(np.isnan(follicle_diff), np.nan, (follicle_diff > 2).astype(float))\n",
    "        waist_minus_hip = waist - hip\n",
    "        bmi_x_age = bmi * age\n",
    "\n",
    "        return [\n",
    "            (\"LH_minus_FSH\", lh - fsh),\n",
    "            (\"LH_over_FSH_ratio\", lh_fsh_ratio),\n",
    "            (\"LH_over_FSH_indicator\", (lh > fsh).astype(float)),\n",
    "            (\"Follicle_Total\", follicle_total),\n",
    "            (\"Follicle_Diff\", follicle_diff),\n",
    "            (\"Follicle_Density_by_Age\", follicle_density),\n",
    "            (\"Avg_Follicle_Size\", avg_fsize_mean),\n",
    "            (\"Waist_Hip_safe\", waist_hip),\n",
    "            (\"Waist_minus_Hip\", waist_minus_hip),\n",
    "            (\"BMI_x_Age\", bmi_x_age),\n",
    "            (\"AMH_log\", amh_log),\n",
    "            (\"AMH_high_flag\", amh_high),\n",
    "            (\"TSH_abnormal_flag\", tsh_flag),\n",
    "            (\"RBS_abnormal_flag\", rbs_flag),\n",
    "            (\"Ovarian_asymmetry\", ovarian_asym),\n",
    "        ]\n",
    "\n",
    "    train = append_features(train, derived_features(train))\n",
    "    val = append_features(val, derived_features(val))\n",
    "    test = append_features(test, derived_features(test))\n",
    "\n",
    "    train = drop_features(train, DROP_FEATURES)\n",
    "    val = drop_features(val, DROP_FEATURES)\n",
    "    test = drop_features(test, DROP_FEATURES)\n",
    "\n",
    "    feature_names = list(train.feature_names)\n",
    "    X_train = np.asarray(train.X)\n",
    "    y_train = np.asarray(train.y).ravel()\n",
    "    y_rank = rank_array(y_train)\n",
    "\n",
    "    scores = []\n",
    "    for index, name in enumerate(feature_names):\n",
    "        column = X_train[:, index]\n",
    "        if np.nanstd(column) == 0 or np.nanstd(y_rank) == 0:\n",
    "            scores.append((name, 0.0))\n",
    "            continue\n",
    "\n",
    "        column_rank = rank_array(column)\n",
    "        valid = ~np.isnan(column_rank) & ~np.isnan(y_rank)\n",
    "        if valid.sum() < 2:\n",
    "            scores.append((name, 0.0))\n",
    "            continue\n",
    "\n",
    "        corr = np.corrcoef(column_rank[valid], y_rank[valid])[0, 1]\n",
    "        if np.isnan(corr):\n",
    "            corr = 0.0\n",
    "        scores.append((name, float(abs(corr))))\n",
    "\n",
    "    scores_sorted = sorted(scores, key=lambda item: item[1], reverse=True)\n",
    "    top_k = min(TOP_K_FEATURES, len(scores_sorted))\n",
    "    top_features = {name for name, _ in scores_sorted[:top_k]}\n",
    "    top_features = top_features.union({name for name in WHITELIST if name in feature_names})\n",
    "\n",
    "    features_to_drop = [name for name in feature_names if name not in top_features]\n",
    "\n",
    "    train = drop_features(train, features_to_drop)\n",
    "    val = drop_features(val, features_to_drop)\n",
    "    test = drop_features(test, features_to_drop)\n",
    "\n",
    "    return DatasetSplits(train=train, val=val, test=test)"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "## 3. Load Data and Build Features"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "metadata": {},
   "outputs": [],
   "source": [
    "splits = load_or_prepare_splits()\n",
    "summary = summarize_dataset(splits)\n",
    "splits = build_features(splits)\n",
    "\n",
    "print(\"Primary metric:\", PRIMARY_METRIC)\n",
    "print(\"Target accuracy:\", TARGET_ACCURACY)\n",
    "print(\"Train rows:\", summary[\"train_rows\"])\n",
    "print(\"Validation rows:\", summary[\"val_rows\"])\n",
    "print(\"Test rows:\", summary[\"test_rows\"])\n",
    "print(\"Feature count after selection:\", len(splits.train.feature_names))\n",
    "print(\"Selected features:\")\n",
    "for name in splits.train.feature_names:\n",
    "    print(\"-\", name)"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "## 4. Train the EBM"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "metadata": {},
   "outputs": [],
   "source": [
    "model = ExplainableBoostingClassifier(**EBM_CONFIG)\n",
    "model.fit(splits.train.X, splits.train.y)\n",
    "model"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "## 5. Evaluate the Model\n",
    "\n",
    "These are the same metrics printed by `train.py`."
   ]
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "metadata": {},
   "outputs": [],
   "source": [
    "val_proba = model.predict_proba(splits.val.X)[:, 1]\n",
    "test_proba = model.predict_proba(splits.test.X)[:, 1]\n",
    "\n",
    "val_metrics = metric_summary(splits.val.y, val_proba, threshold=0.5)\n",
    "test_metrics = metric_summary(splits.test.y, test_proba, threshold=0.5)\n",
    "interaction_count = getattr(model, \"interactions_\", [])\n",
    "\n",
    "print(\"---\")\n",
    "print(f\"primary_metric:         {PRIMARY_METRIC}\")\n",
    "print(f\"target_accuracy:        {TARGET_ACCURACY:.3f}\")\n",
    "print(f\"val_accuracy:           {val_metrics.accuracy:.6f}\")\n",
    "print(f\"val_balanced_accuracy:  {val_metrics.balanced_accuracy:.6f}\")\n",
    "print(f\"val_f1:                 {val_metrics.f1:.6f}\")\n",
    "print(f\"val_roc_auc:            {val_metrics.roc_auc:.6f}\")\n",
    "print(f\"test_accuracy:          {test_metrics.accuracy:.6f}\")\n",
    "print(f\"test_balanced_accuracy: {test_metrics.balanced_accuracy:.6f}\")\n",
    "print(f\"test_f1:                {test_metrics.f1:.6f}\")\n",
    "print(f\"test_roc_auc:           {test_metrics.roc_auc:.6f}\")\n",
    "print(f\"feature_count:          {len(splits.train.feature_names)}\")\n",
    "print(f\"train_rows:             {summary['train_rows']}\")\n",
    "print(f\"val_rows:               {summary['val_rows']}\")\n",
    "print(f\"test_rows:              {summary['test_rows']}\")\n",
    "print(f\"ebm_interactions:       {len(interaction_count)}\")"
   ]
  }
 ],
 "metadata": {
  "kernelspec": {
   "display_name": "Python 3",
   "language": "python",
   "name": "python3"
  },
  "language_info": {
   "codemirror_mode": {
    "name": "ipython",
    "version": 3
   },
   "file_extension": ".py",
   "mimetype": "text/x-python",
   "name": "python",
   "nbconvert_exporter": "python",
   "pygments_lexer": "ipython3",
   "version": "3.11"
  }
 },
 "nbformat": 4,
 "nbformat_minor": 5
}
```
