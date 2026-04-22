# PCOS EBM Autoresearch Program

This run is dedicated to improving PCOS diagnosis performance with an
Explainable Boosting Machine on the dataset prepared by `prepare.py`.

## Goal

Primary objective: maximize `val_accuracy`

Hard target: push `val_accuracy` above `0.90`

Secondary objectives:
- preserve interpretability
- avoid leakage
- keep the code reasonably simple

## Files

- `prepare.py` - fixed harness, do not modify during experiments
- `train.py` - the only file the agent should modify

## Setup

1. Run the fixed prep once:
   `uv run autoresearch/pcos_ebm/prepare.py`
2. Create `results.tsv` with this header if it does not exist:

```tsv
commit	val_accuracy	test_accuracy	test_roc_auc	status	description
```

3. First run must be the baseline:
   `uv run autoresearch/pcos_ebm/train.py > run.log 2>&1`
4. The autonomous loop can be launched with:
   `uv run autoresearch/pcos_ebm/agent.py --iterations 5`

## Rules

- Keep the model family as `ExplainableBoostingClassifier`
- Do not use XGBoost, random forest, logistic regression, or ensembles with
  other model families
- Do not change the fixed split generation or metrics in `prepare.py`
- Do not leak validation or test information into training
- Prefer changes in `train.py` that improve both validation accuracy and test
  robustness

## Good Experiment Ideas

- tune `learning_rate`
- tune `outer_bags`, `inner_bags`, `max_bins`, `max_leaves`, `min_samples_leaf`
- tune `interactions`
- add clinically sensible derived features:
  - LH/FSH imbalance indicators
  - follicle totals and asymmetry
  - anthropometric ratios or centered variants
  - menstrual irregularity composites
- prune noisy or redundant columns when it helps

## Keep / Discard Policy

- `keep` if `val_accuracy` improves
- `discard` if `val_accuracy` is equal or worse unless the code becomes much
  simpler with no meaningful regression
- `crash` if the run fails after a few quick fixes

## Output

The training script prints:

- `val_accuracy`
- `test_accuracy`
- `val_balanced_accuracy`
- `test_roc_auc`
- `feature_count`
- `ebm_interactions`

Log each run in `results.tsv`.
