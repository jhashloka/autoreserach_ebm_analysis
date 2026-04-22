# XGBoost Results

**Execution Date:** March 23, 2026  
**Model:** `XGBClassifier`  
**Script:** `autoresearch/pcos_ebm/train.py`  
**Change Scope:** Model swapped from EBM to XGBoost while keeping the rest of the pipeline the same

---

## Summary

This run keeps the existing:

- feature engineering
- feature selection
- threshold search
- train/validation/test split
- 5-fold stratified cross-validation with nested threshold tuning

Only the model was changed from `ExplainableBoostingClassifier` to `XGBClassifier`.

---

## Key Results

### Cross-Validation

- **CV mean accuracy:** `0.884544`
- **CV accuracy std:** `0.033974`
- **CV mean balanced accuracy:** `0.869600`
- **CV mean F1-score:** `0.823807`
- **CV mean ROC-AUC:** `0.953927`
- **CV mean threshold:** `0.401000`

### Standard Split Metrics

- **Validation accuracy:** `0.925926`
- **Validation balanced accuracy:** `0.935315`
- **Validation F1-score:** `0.892857`
- **Validation ROC-AUC:** `0.972727`
- **Test accuracy:** `0.841463`
- **Test balanced accuracy:** `0.844108`
- **Test F1-score:** `0.779661`
- **Test ROC-AUC:** `0.952189`

---

## Fold-by-Fold CV Results

| Fold | Threshold | Accuracy |
| ---- | --------- | -------- |
| 1    | 0.400     | 0.934783 |
| 2    | 0.320     | 0.847826 |
| 3    | 0.565     | 0.858696 |
| 4    | 0.520     | 0.891304 |
| 5    | 0.200     | 0.890110 |

---

## Interpretation

Compared with the earlier EBM run, this XGBoost version keeps a strong ROC-AUC but produces weaker generalization accuracy on the held-out test set.

The main takeaway from this run is:

- **Validation accuracy stayed high**
- **Cross-validation accuracy dropped to about 88.45%**
- **Test accuracy dropped to about 84.15%**

So on this dataset and with this fixed pipeline, **XGBoost performs worse than the EBM setup** for final classification accuracy.

---

## Run Output

```text
---
model_type:             XGBClassifier
cv_scheme:              stratified_5_fold_nested_threshold
cv_rows:                459
cv_accuracy_mean:       0.884544
cv_accuracy_std:        0.033974
cv_balanced_acc_mean:   0.869600
cv_f1_mean:             0.823807
cv_roc_auc_mean:        0.953927
cv_threshold_mean:      0.401000
cv_fold_1_threshold:  0.400
cv_fold_1_accuracy:   0.934783
cv_fold_2_threshold:  0.320
cv_fold_2_accuracy:   0.847826
cv_fold_3_threshold:  0.565
cv_fold_3_accuracy:   0.858696
cv_fold_4_threshold:  0.520
cv_fold_4_accuracy:   0.891304
cv_fold_5_threshold:  0.200
cv_fold_5_accuracy:   0.890110
best_threshold:         0.17
primary_metric:         val_accuracy
target_accuracy:        0.900
val_accuracy:           0.925926
val_balanced_accuracy:  0.935315
val_f1:                 0.892857
val_roc_auc:            0.972727
test_accuracy:          0.841463
test_balanced_accuracy: 0.844108
test_f1:                0.779661
test_roc_auc:           0.952189
feature_count:          25
train_rows:             378
val_rows:               81
test_rows:              82
tree_count:             400
```
