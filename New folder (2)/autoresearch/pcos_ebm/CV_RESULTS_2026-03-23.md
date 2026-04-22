# Cross-Validation Results

**Execution Date:** March 23, 2026  
**Model:** Explainable Boosting Machine (EBM) for PCOS Classification  
**Script:** `autoresearch/pcos_ebm/train.py`  
**Evaluation Update:** Added 5-fold stratified cross-validation with nested threshold tuning

---

## Summary

The updated training pipeline was run with a 5-fold stratified cross-validation procedure on the combined development set (`train + val`), while keeping the held-out test set untouched.

This gives a more reliable estimate of real generalization than a single validation split.

### Key Results

- **Cross-validation mean accuracy:** `0.893239`
- **Cross-validation accuracy std:** `0.024818`
- **Cross-validation mean balanced accuracy:** `0.883013`
- **Cross-validation mean F1-score:** `0.839724`
- **Cross-validation mean ROC-AUC:** `0.960596`
- **Mean selected threshold across folds:** `0.414000`

### Standard Split Metrics From The Same Run

- **Validation accuracy:** `0.925926`
- **Validation balanced accuracy:** `0.904895`
- **Validation F1-score:** `0.880000`
- **Validation ROC-AUC:** `0.967832`
- **Test accuracy:** `0.890244`
- **Test balanced accuracy:** `0.880471`
- **Test F1-score:** `0.836364`
- **Test ROC-AUC:** `0.953535`

---

## Interpretation

The main takeaway is that the model's **cross-validated accuracy (`89.32%`) is very close to the held-out test accuracy (`89.02%`)**.

This suggests that the single validation score of **92.59%** is optimistic and likely reflects variance from the small validation split rather than true real-world performance.

A reasonable estimate of expected generalization for this configuration is therefore:

- **about 89% accuracy**
- **about 88% balanced accuracy**
- **about 0.96 ROC-AUC**

---

## Fold-by-Fold Results

| Fold | Threshold | Accuracy |
| ---- | --------- | -------- |
| 1    | 0.440     | 0.923913 |
| 2    | 0.310     | 0.869565 |
| 3    | 0.385     | 0.869565 |
| 4    | 0.585     | 0.913043 |
| 5    | 0.350     | 0.890110 |

---

## Run Output

```text
---
cv_scheme:              stratified_5_fold_nested_threshold
cv_rows:                459
cv_accuracy_mean:       0.893239
cv_accuracy_std:        0.024818
cv_balanced_acc_mean:   0.883013
cv_f1_mean:             0.839724
cv_roc_auc_mean:        0.960596
cv_threshold_mean:      0.414000
cv_fold_1_threshold:  0.440
cv_fold_1_accuracy:   0.923913
cv_fold_2_threshold:  0.310
cv_fold_2_accuracy:   0.869565
cv_fold_3_threshold:  0.385
cv_fold_3_accuracy:   0.869565
cv_fold_4_threshold:  0.585
cv_fold_4_accuracy:   0.913043
cv_fold_5_threshold:  0.350
cv_fold_5_accuracy:   0.890110
best_threshold:         0.39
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

---

## Conclusion

Adding cross-validation confirms that this model is strong, but its true performance is closer to **89% accuracy** than the best single validation number of **92.59%**.

So for reporting and decision-making:

- Use **cross-validation mean accuracy** as the better estimate of expected performance
- Use **test accuracy** as the final held-out reference
- Treat the single validation score as useful for tuning, but not as the best estimate of deployment performance
