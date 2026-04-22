# Run 4 Results

## Change Set

This run updated `train.py` only with the requested changes:

- EBM hyperparameters:
  - `learning_rate=0.02`
  - `max_bins=64`
  - `max_leaves=6`
  - `min_samples_leaf=4`
  - `max_rounds=40000`
  - `outer_bags=150`
  - `inner_bags=15`
- `TOP_K_FEATURES` reduced from `25` to `20`
- `WHITELIST` replaced with the requested 11-feature set
- `DROP_FEATURES` explicitly set to:
  - `Waist_minus_Hip`
  - `BMI_x_Age`
  - `Age_centered`
  - `RBS_abnormal_flag`
  - `TSH_abnormal_flag`
  - `Ovarian_asymmetry`
  - `LH_over_FSH_indicator`
- Appended derived features:
  - `AMH_squared`
  - `Follicle_LH_AMH_triple`
- Threshold search widened to `0.15..0.70` with step `0.005`

`prepare.py` was not modified.

## Command Run

```powershell
uv run pcos_ebm/train.py
```

## Output Metrics

```text
best_threshold: 0.39
primary_metric:         val_accuracy
target_accuracy:        0.900
val_accuracy:           0.925926
val_balanced_accuracy:  0.904895
val_f1:                 0.880000
val_roc_auc:            0.967832
test_accuracy:          0.890244
test_balanced_accuracy: 0.880471
test_f1:                0.836364
test_roc_auc:           0.953535
feature_count:          25
train_rows:             378
val_rows:               81
test_rows:              82
ebm_interactions:       0
```

## Notes

- Validation accuracy reached `0.925926`.
- Test accuracy reached `0.890244`.
- Even with `TOP_K_FEATURES=20`, the final retained feature count is `25` because whitelist features are unioned back into the selected set.
