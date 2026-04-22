# PCOS EBM Autoresearch Report

## Goal

Optimize an `ExplainableBoostingClassifier` for the PCOS dataset derived from
`EBM-main/ebm_code.ipynb`, while keeping the model family interpretable and
using the autoresearch-style experiment loop.

## Benchmark Setup

- Fixed data harness: `prepare.py`
- Editable experiment surface: `train.py`
- Autonomous runner: `agent.py`
- Primary optimization metric: `val_accuracy`
- Fixed split sizes:
  - train: 378 rows
  - validation: 81 rows
  - test: 82 rows

## Important Note About Accuracy Steps

Validation accuracy moves in coarse jumps because the validation set has only
81 rows. One more correct prediction changes accuracy by:

- `1 / 81 = 0.012345679`

This is why many experiments repeat values such as `0.888889`, `0.901235`, and
`0.913580`.

## Best Result

Recovered and verified best run:

- validation accuracy: `0.913580`
- validation balanced accuracy: `0.875524`
- validation F1: `0.851064`
- validation ROC AUC: `0.952448`
- test accuracy: `0.914634`
- test balanced accuracy: `0.889226`
- test F1: `0.862745`
- test ROC AUC: `0.956229`
- active feature count: `29`

Interpretation:

- `0.913580` means the model correctly classified `74 / 81` validation patients
- `0.914634` means the model correctly classified `75 / 82` test patients

## Progression

### Original notebook result

From `EBM-main/ebm_code.ipynb`:

- EBM accuracy: `0.8588957055`

### Autoresearch harness results

1. Baseline harness run:
   - `val_accuracy = 0.876543`
2. First kept improvement:
   - `val_accuracy = 0.901235`
3. Best recovered run:
   - `val_accuracy = 0.913580`

### Improvement from original notebook to best recovered run

- `0.858896 -> 0.913580`
- absolute gain: `+0.054684`
- about `+5.47 percentage points`

### Improvement from harness baseline to best recovered run

- `0.876543 -> 0.913580`
- absolute gain: `+0.037037`
- exactly `+3 / 81` more validation patients classified correctly

## What Changed In The Best Run

The best recovered run combined four ideas:

1. **Focused clinical feature engineering**
   - `LH_over_FSH_ratio`
   - `LH_over_FSH_indicator`
   - `Follicle_Total`
   - `Follicle_Diff`
   - `Follicle_Density_by_Age`
   - `Avg_Follicle_Size`
   - `Waist_Hip_safe`
   - `Waist_minus_Hip`
   - `BMI_x_Age`
   - `AMH_log`
   - `AMH_high_flag`
   - `TSH_abnormal_flag`
   - `RBS_abnormal_flag`
   - `Ovarian_asymmetry`

2. **Training-only Spearman-style feature filtering**
   - rank-transform features
   - compute rank correlation with the training labels only
   - keep top-ranked features without leaking validation/test information

3. **Clinical whitelist retention**
   - always retain core PCOS features such as AMH, LH, FSH, follicle counts,
     BMI, age, and waist:hip ratio

4. **Moderately stronger EBM hyperparameters**
   - higher `outer_bags`
   - nonzero `inner_bags`
   - higher `max_leaves`
   - slightly higher `learning_rate`
   - smaller `min_samples_leaf`

## Code Locations

### Current best end-to-end code

- Fixed benchmark and splits:
  - `autoresearch/pcos_ebm/prepare.py`
- Best verified training code:
  - `autoresearch/pcos_ebm/train.py`
- Autonomous experiment runner:
  - `autoresearch/pcos_ebm/agent.py`

### Snapshots

- Best recovered code snapshot:
  - `autoresearch/pcos_ebm/snapshots/train_best_0913580.py`
- Earlier kept code snapshot:
  - `autoresearch/pcos_ebm/snapshots/train_best_0901235.py`

### Logs

- Experiment history:
  - `autoresearch/pcos_ebm/results.tsv`
- API usage log:
  - `autoresearch/pcos_ebm/api_usage.tsv`

## Reproduction

From the project root with the active `venv`:

```powershell
python autoresearch\pcos_ebm\prepare.py
python autoresearch\pcos_ebm\train.py
```

The verified best code currently lives in `autoresearch/pcos_ebm/train.py`.
