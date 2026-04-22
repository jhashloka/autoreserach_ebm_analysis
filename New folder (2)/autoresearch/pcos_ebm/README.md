# PCOS EBM Autoresearch

This folder adapts the `autoresearch` workflow to a tabular PCOS diagnosis task.

The goal is simple: use autonomous experiments to push the
`ExplainableBoostingClassifier` above `90%` validation accuracy on the cleaned
PCOS dataset derived from `EBM-main/ebm_code.ipynb`.

## Structure

- `prepare.py` - fixed dataset loading, cleaning, splitting, and evaluation
  utilities. Do not modify during experiments.
- `train.py` - the agent-edited experiment file. Keep the model as EBM only.
- `agent.py` - the OpenAI-backed autonomous experiment loop.
- `program.md` - instructions for the experiment agent.

## Dataset Notes

The source notebook merges two files, but the infertility CSV uses patient IDs
`10001..10541` while the Excel sheet uses `1..541`. In practice, the notebook's
effective training data comes from the Excel sheet. This harness intentionally
loads the Excel source directly and reproduces the notebook cleaning steps in a
deterministic script.

## Baseline Workflow

1. Install dependencies from the repo root: `uv sync`
2. Build the fixed cached splits: `uv run autoresearch/pcos_ebm/prepare.py`
3. Run one experiment: `uv run autoresearch/pcos_ebm/train.py`
4. To run the autonomous loop, add `OPENAI_API_KEY` to `.env` and run:
   `uv run autoresearch/pcos_ebm/agent.py --iterations 5`

The training script prints a concise summary with validation accuracy,
test accuracy, ROC AUC, and the number of active features.

The agent script:

- loads `OPENAI_API_KEY` from `pcos_ebm/.env`
- logs a baseline if none exists
- asks OpenAI for exactly one new `train.py` experiment at a time
- runs the candidate
- keeps the edit only if `val_accuracy` improves
- restores the previous `train.py` on `discard` or `crash`
- logs outcomes to `results.tsv`

## Experiment Policy

- Primary objective: `val_accuracy`
- Success target: `val_accuracy > 0.90`
- Model family: `ExplainableBoostingClassifier` only
- Allowed search space:
  - hyperparameters
  - interaction count / interaction selection
  - feature engineering from existing columns
  - clinically sensible feature pruning
- Not allowed:
  - changing the fixed split logic in `prepare.py`
  - switching away from EBM
  - leaking validation or test labels into training
