# Implementation Plan: PCOS EBM Optimization

This plan adapts the `autoresearch` workflow to the PCOS dataset used in
`EBM-main/ebm_code.ipynb`, with one clear objective:

- maximize `ExplainableBoostingClassifier` validation accuracy
- push validation accuracy above `90%`

## Implemented Structure

### [NEW] `autoresearch/pcos_ebm/`
A dedicated autoresearch-style harness for tabular PCOS experiments.

#### [NEW] `autoresearch/pcos_ebm/prepare.py`
- Fixed data preparation and evaluation harness.
- Reads `EBM-main/PCOS_data_without_infertility.xlsx` directly.
- Reproduces the notebook cleaning logic deterministically.
- Builds fixed train/validation/test splits with `random_state=42`.
- Exposes helper functions for feature appending, feature dropping, and metric
  calculation.

#### [NEW] `autoresearch/pcos_ebm/train.py`
- The only file the experiment agent should edit.
- Trains an `ExplainableBoostingClassifier` only.
- Starts with a baseline set of EBM hyperparameters and a few interpretable
  derived features.
- Prints the metrics needed for keep/discard decisions.

#### [NEW] `autoresearch/pcos_ebm/program.md`
- Experiment instructions specialized for PCOS EBM optimization.
- Sets `val_accuracy` as the primary metric.
- Enforces the EBM-only rule and the `> 0.90` target.

#### [NEW] `autoresearch/pcos_ebm/README.md`
- Documents the new workflow and the rationale for the fixed dataset harness.

### [UPDATED] `autoresearch/pyproject.toml`
- Adds `interpret`
- Adds `scikit-learn`

## Benchmark Policy

- Primary metric: `val_accuracy`
- Secondary metrics:
  - `test_accuracy`
  - `val_balanced_accuracy`
  - `test_roc_auc`
- Fixed split ratios:
  - train: `70%`
  - validation: `15%`
  - test: `15%`

## Notes on Data Fidelity

The original notebook merges the infertility CSV with the Excel dataset, but
the patient identifiers do not align (`10001..10541` vs `1..541`). As a result,
the effective modeling data comes from the Excel sheet after cleaning. The new
harness makes that behavior explicit and reproducible.

## Next Execution Steps

1. Install dependencies from the repo root:
   - `uv sync`
2. Build fixed cached splits:
   - `uv run autoresearch/pcos_ebm/prepare.py`
3. Run the baseline EBM experiment:
   - `uv run autoresearch/pcos_ebm/train.py`
4. Start the autoresearch loop with `autoresearch/pcos_ebm/program.md`
