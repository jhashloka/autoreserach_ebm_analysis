"""
Autonomous OpenAI-backed experiment runner for PCOS EBM autoresearch.

This script keeps `prepare.py` fixed, iterates only on `train.py`, and logs
keep/discard outcomes in `results.tsv`.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import subprocess
import sys
import textwrap
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List

import requests

ROOT_DIR = Path(__file__).resolve().parent
TRAIN_PATH = ROOT_DIR / "train.py"
PROGRAM_PATH = ROOT_DIR / "program.md"
README_PATH = ROOT_DIR / "README.md"
RESULTS_PATH = ROOT_DIR / "results.tsv"
RUN_LOG_PATH = ROOT_DIR / "run.log"
STATE_PATH = ROOT_DIR / "agent_state.json"
ENV_PATH = ROOT_DIR / ".env"
METADATA_PATH = ROOT_DIR.parents[1] / ".cache" / "autoresearch_pcos_ebm" / "pcos_metadata.json"
USAGE_PATH = ROOT_DIR / "api_usage.tsv"

RESULTS_HEADER = [
    "commit",
    "val_accuracy",
    "test_accuracy",
    "test_roc_auc",
    "status",
    "description",
]
USAGE_HEADER = [
    "timestamp",
    "run_id",
    "model",
    "request_kind",
    "input_tokens",
    "cached_input_tokens",
    "output_tokens",
    "cost_usd",
]
METRIC_PATTERN = re.compile(r"^([a-z_]+):\s+(.+?)\s*$", re.MULTILINE)
MODEL_PRICING_PER_MILLION = {
    "gpt-5-mini": {"input": 0.25, "cached_input": 0.025, "output": 2.0},
    "gpt-5": {"input": 1.25, "cached_input": 0.125, "output": 10.0},
    "gpt-5.1": {"input": 1.25, "cached_input": 0.125, "output": 10.0},
    "gpt-5.2": {"input": 1.75, "cached_input": 0.175, "output": 14.0},
    "gpt-5-codex": {"input": 1.25, "cached_input": 0.125, "output": 10.0},
    "gpt-5.1-codex": {"input": 1.25, "cached_input": 0.125, "output": 10.0},
    "gpt-5.1-codex-max": {"input": 1.25, "cached_input": 0.125, "output": 10.0},
    "gpt-5.2-codex": {"input": 1.75, "cached_input": 0.175, "output": 14.0},
}


@dataclass
class ExperimentResult:
    status: str
    val_accuracy: float
    test_accuracy: float
    test_roc_auc: float
    stdout: str
    stderr: str


@dataclass
class ApiUsage:
    input_tokens: int
    cached_input_tokens: int
    output_tokens: int
    cost_usd: float


def load_dotenv(path: Path = ENV_PATH) -> None:
    if not path.exists():
        return

    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        os.environ.setdefault(key, value)


def ensure_results_file() -> None:
    if RESULTS_PATH.exists():
        return
    RESULTS_PATH.write_text("\t".join(RESULTS_HEADER) + "\n", encoding="utf-8")


def ensure_usage_file() -> None:
    if USAGE_PATH.exists():
        return
    USAGE_PATH.write_text("\t".join(USAGE_HEADER) + "\n", encoding="utf-8")


def read_results() -> List[Dict[str, str]]:
    ensure_results_file()
    with RESULTS_PATH.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        return list(reader)


def append_result(
    run_id: str,
    val_accuracy: float,
    test_accuracy: float,
    test_roc_auc: float,
    status: str,
    description: str,
) -> None:
    ensure_results_file()
    with RESULTS_PATH.open("a", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, delimiter="\t")
        writer.writerow([
            run_id,
            f"{val_accuracy:.6f}",
            f"{test_accuracy:.6f}",
            f"{test_roc_auc:.6f}",
            status,
            description,
        ])


def read_usage_rows() -> List[Dict[str, str]]:
    ensure_usage_file()
    with USAGE_PATH.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        return list(reader)


def append_usage(
    run_id: str,
    model: str,
    request_kind: str,
    usage: ApiUsage,
) -> None:
    ensure_usage_file()
    with USAGE_PATH.open("a", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, delimiter="\t")
        writer.writerow([
            datetime.now().isoformat(timespec="seconds"),
            run_id,
            model,
            request_kind,
            usage.input_tokens,
            usage.cached_input_tokens,
            usage.output_tokens,
            f"{usage.cost_usd:.6f}",
        ])


def total_api_spend_usd() -> float:
    return sum(float(row["cost_usd"]) for row in read_usage_rows())


def best_kept_val_accuracy() -> float | None:
    best = None
    for row in read_results():
        if row["status"] != "keep":
            continue
        score = float(row["val_accuracy"])
        if best is None or score > best:
            best = score
    return best


def summarize_recent_results(limit: int = 8) -> str:
    rows = read_results()
    if not rows:
        return "No experiments logged yet."

    recent = rows[-limit:]
    lines = []
    for row in recent:
        lines.append(
            f"{row['commit']} | val={row['val_accuracy']} | test={row['test_accuracy']} "
            f"| auc={row['test_roc_auc']} | {row['status']} | {row['description']}"
        )
    return "\n".join(lines)


def load_metadata() -> str:
    if not METADATA_PATH.exists():
        return "{}"
    return METADATA_PATH.read_text(encoding="utf-8")


def canonical_model_name(model: str) -> str:
    return model.strip().lower()


def get_pricing(model: str) -> Dict[str, float]:
    canonical = canonical_model_name(model)
    if canonical not in MODEL_PRICING_PER_MILLION:
        supported = ", ".join(sorted(MODEL_PRICING_PER_MILLION))
        raise RuntimeError(
            f"No pricing table configured for model {model!r}. "
            f"Set OPENAI_MODEL to a supported model or add pricing. Supported: {supported}"
        )
    return MODEL_PRICING_PER_MILLION[canonical]


def approximate_tokens(text: str) -> int:
    if not text:
        return 0
    return max(1, int(len(text) / 3.0))


def estimate_max_call_cost_usd(
    model: str,
    current_train: str,
    program_text: str,
    readme_text: str,
    metadata_json: str,
    recent_results: str,
    max_output_tokens: int,
) -> float:
    pricing = get_pricing(model)
    prompt_text = "\n".join([
        current_train,
        program_text,
        readme_text,
        metadata_json,
        recent_results,
    ])
    estimated_input_tokens = int(approximate_tokens(prompt_text) * 1.35) + 1500
    estimated_output_tokens = max_output_tokens
    return (
        estimated_input_tokens * pricing["input"] / 1_000_000.0
        + estimated_output_tokens * pricing["output"] / 1_000_000.0
    )


def parse_metrics(text: str) -> Dict[str, str]:
    metrics: Dict[str, str] = {}
    for key, value in METRIC_PATTERN.findall(text):
        metrics[key] = value
    return metrics


def run_training(python_executable: str, timeout_seconds: int) -> ExperimentResult:
    command = [python_executable, str(TRAIN_PATH)]
    try:
        completed = subprocess.run(
            command,
            cwd=str(ROOT_DIR),
            capture_output=True,
            text=True,
            timeout=timeout_seconds,
            env=os.environ.copy(),
        )
        combined = completed.stdout + ("\n" + completed.stderr if completed.stderr else "")
        RUN_LOG_PATH.write_text(combined, encoding="utf-8")
    except subprocess.TimeoutExpired as exc:
        stdout = exc.stdout if isinstance(exc.stdout, str) else (exc.stdout.decode("utf-8", errors="replace") if exc.stdout else "")
        stderr = exc.stderr if isinstance(exc.stderr, str) else (exc.stderr.decode("utf-8", errors="replace") if exc.stderr else "")
        timeout_message = f"\nTRAIN_TIMEOUT: exceeded {timeout_seconds} seconds"
        combined = stdout + ("\n" + stderr if stderr else "") + timeout_message
        RUN_LOG_PATH.write_text(combined, encoding="utf-8")
        return ExperimentResult("crash", 0.0, 0.0, 0.0, stdout, stderr + timeout_message)

    if completed.returncode != 0:
        return ExperimentResult("crash", 0.0, 0.0, 0.0, completed.stdout, completed.stderr)

    metrics = parse_metrics(completed.stdout)
    required = ("val_accuracy", "test_accuracy", "test_roc_auc")
    if not all(key in metrics for key in required):
        return ExperimentResult("crash", 0.0, 0.0, 0.0, completed.stdout, completed.stderr)

    return ExperimentResult(
        status="ok",
        val_accuracy=float(metrics["val_accuracy"]),
        test_accuracy=float(metrics["test_accuracy"]),
        test_roc_auc=float(metrics["test_roc_auc"]),
        stdout=completed.stdout,
        stderr=completed.stderr,
    )


def extract_response_text(response_json: Dict[str, Any]) -> str:
    parts: List[str] = []
    for item in response_json.get("output", []):
        if item.get("type") != "message":
            continue
        for content in item.get("content", []):
            if content.get("type") in {"output_text", "text"}:
                parts.append(content.get("text", ""))
            elif content.get("type") == "refusal":
                raise RuntimeError(f"Model refused the request: {content.get('refusal', '')}")
    if not parts:
        raise RuntimeError(f"No text content returned by Responses API: {json.dumps(response_json)[:1000]}")
    return "".join(parts)


def extract_usage(response_json: Dict[str, Any], model: str) -> ApiUsage:
    usage_block = response_json.get("usage") or {}
    input_tokens = int(usage_block.get("input_tokens", 0))
    output_tokens = int(usage_block.get("output_tokens", 0))
    cached_input_tokens = int((usage_block.get("input_tokens_details") or {}).get("cached_tokens", 0))
    uncached_input_tokens = max(0, input_tokens - cached_input_tokens)
    pricing = get_pricing(model)
    cost_usd = (
        uncached_input_tokens * pricing["input"] / 1_000_000.0
        + cached_input_tokens * pricing["cached_input"] / 1_000_000.0
        + output_tokens * pricing["output"] / 1_000_000.0
    )
    return ApiUsage(
        input_tokens=input_tokens,
        cached_input_tokens=cached_input_tokens,
        output_tokens=output_tokens,
        cost_usd=cost_usd,
    )


def call_openai_for_candidate(
    model: str,
    reasoning_effort: str | None,
    run_id: str,
    max_cost_usd: float | None,
) -> tuple[Dict[str, str], ApiUsage]:
    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError("OPENAI_API_KEY is not set. Put it in pcos_ebm/.env or the environment.")

    current_train = TRAIN_PATH.read_text(encoding="utf-8")
    program_text = PROGRAM_PATH.read_text(encoding="utf-8")
    readme_text = README_PATH.read_text(encoding="utf-8")
    metadata_json = load_metadata()
    recent_results = summarize_recent_results()
    best_score = best_kept_val_accuracy()

    instructions = textwrap.dedent(
        """
        You are an autonomous ML research agent optimizing a PCOS diagnosis
        ExplainableBoostingClassifier. You may modify only train.py. Keep the
        model family as ExplainableBoostingClassifier. Do not touch data splits,
        do not add leakage, do not use any other model family, and preserve the
        printed metric keys used by the experiment runner.

        Prefer one clear experiment at a time. Target validation accuracy above
        0.90 while preserving interpretability and robustness. Use only imports
        already available in the repo or the Python standard library.

        Return valid JSON matching the schema exactly. The train_py field must be
        a complete replacement file for train.py.
        """
    ).strip()

    user_prompt = textwrap.dedent(
        f"""
        Goal: improve val_accuracy on the fixed PCOS benchmark.

        Best kept val_accuracy so far: {best_score if best_score is not None else 'none yet'}

        Recent results:
        {recent_results}

        Fixed benchmark metadata:
        {metadata_json}

        README:
        {readme_text}

        Program:
        {program_text}

        Current train.py:
        ```python
        {current_train}
        ```

        Propose exactly one new experiment. The updated train.py must remain
        runnable as a standalone script and must continue printing:
        - val_accuracy
        - val_balanced_accuracy
        - val_f1
        - val_roc_auc
        - test_accuracy
        - test_balanced_accuracy
        - test_f1
        - test_roc_auc
        - feature_count
        - ebm_interactions
        """
    ).strip()

    max_output_tokens = 9000
    estimated_max_cost = estimate_max_call_cost_usd(
        model=model,
        current_train=current_train,
        program_text=program_text,
        readme_text=readme_text,
        metadata_json=metadata_json,
        recent_results=recent_results,
        max_output_tokens=max_output_tokens,
    )
    spend_before = total_api_spend_usd()
    if max_cost_usd is not None and spend_before + estimated_max_cost > max_cost_usd:
        raise RuntimeError(
            f"Stopping before next model call: spend ${spend_before:.4f} + "
            f"estimated next-call max ${estimated_max_cost:.4f} would exceed budget ${max_cost_usd:.2f}."
        )

    payload: Dict[str, Any] = {
        "model": model,
        "instructions": instructions,
        "input": user_prompt,
        "max_output_tokens": max_output_tokens,
        "text": {
            "format": {
                "type": "json_schema",
                "name": "pcos_ebm_experiment",
                "strict": True,
                "schema": {
                    "type": "object",
                    "additionalProperties": False,
                    "properties": {
                        "description": {"type": "string"},
                        "reasoning_summary": {"type": "string"},
                        "train_py": {"type": "string"},
                    },
                    "required": ["description", "reasoning_summary", "train_py"],
                },
            }
        },
    }
    if reasoning_effort:
        payload["reasoning"] = {"effort": reasoning_effort}

    response = requests.post(
        os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1") + "/responses",
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
        json=payload,
        timeout=300,
    )
    response.raise_for_status()
    response_json = response.json()
    usage = extract_usage(response_json, model)
    append_usage(run_id, model, "candidate", usage)
    spend_after = total_api_spend_usd()
    if max_cost_usd is not None and spend_after > max_cost_usd:
        raise RuntimeError(
            f"API budget exceeded after call: spent ${spend_after:.4f}, budget ${max_cost_usd:.2f}."
        )

    text = extract_response_text(response_json)
    proposal = json.loads(text)

    for required_key in ("description", "reasoning_summary", "train_py"):
        if required_key not in proposal:
            raise RuntimeError(f"Responses output missing {required_key!r}")

    return proposal, usage


def validate_candidate_source(source: str) -> None:
    if "ExplainableBoostingClassifier" not in source:
        raise RuntimeError("Candidate train.py no longer uses ExplainableBoostingClassifier")
    if "val_accuracy" not in source or "test_accuracy" not in source:
        raise RuntimeError("Candidate train.py does not appear to preserve required outputs")
    compile(source, str(TRAIN_PATH), "exec")


def save_state(payload: Dict[str, Any]) -> None:
    STATE_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def run_baseline_if_needed(python_executable: str, timeout_seconds: int) -> None:
    existing_kept = best_kept_val_accuracy()
    if existing_kept is not None:
        return

    result = run_training(python_executable, timeout_seconds)
    run_id = datetime.now().strftime("baseline-%Y%m%d-%H%M%S")
    if result.status == "ok":
        append_result(
            run_id,
            result.val_accuracy,
            result.test_accuracy,
            result.test_roc_auc,
            "keep",
            "baseline",
        )
    else:
        append_result(run_id, 0.0, 0.0, 0.0, "crash", "baseline crash")
        raise RuntimeError("Baseline run failed. Check run.log before starting the agent loop.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Autonomous OpenAI-backed PCOS EBM experiment runner")
    parser.add_argument("--iterations", type=int, default=1, help="Number of experiment proposals to try")
    parser.add_argument("--timeout", type=int, default=300, help="Max seconds per train.py run")
    parser.add_argument("--python", dest="python_executable", default=sys.executable, help="Python executable for training runs")
    parser.add_argument("--model", default=os.environ.get("OPENAI_MODEL", "gpt-5-mini"), help="OpenAI model to use")
    parser.add_argument("--max-cost-usd", type=float, default=3.50, help="Hard cumulative API spend cap")
    parser.add_argument(
        "--reasoning-effort",
        default=os.environ.get("OPENAI_REASONING_EFFORT", ""),
        help="Optional Responses API reasoning effort",
    )
    args = parser.parse_args()

    load_dotenv()
    ensure_results_file()
    ensure_usage_file()
    run_baseline_if_needed(args.python_executable, args.timeout)

    failures = 0
    for _ in range(args.iterations):
        original_source = TRAIN_PATH.read_text(encoding="utf-8")
        run_id = datetime.now().strftime("run-%Y%m%d-%H%M%S")
        proposal, usage = call_openai_for_candidate(
            model=args.model,
            reasoning_effort=args.reasoning_effort or None,
            run_id=run_id,
            max_cost_usd=args.max_cost_usd,
        )
        validate_candidate_source(proposal["train_py"])
        TRAIN_PATH.write_text(proposal["train_py"], encoding="utf-8")

        result = run_training(args.python_executable, args.timeout)
        best_before = best_kept_val_accuracy()

        if result.status == "ok" and (best_before is None or result.val_accuracy > best_before):
            append_result(
                run_id,
                result.val_accuracy,
                result.test_accuracy,
                result.test_roc_auc,
                "keep",
                proposal["description"],
            )
            save_state(
                {
                    "last_status": "keep",
                    "last_run_id": run_id,
                    "last_val_accuracy": result.val_accuracy,
                    "last_test_accuracy": result.test_accuracy,
                    "last_test_roc_auc": result.test_roc_auc,
                    "last_description": proposal["description"],
                    "last_reasoning_summary": proposal["reasoning_summary"],
                    "last_api_cost_usd": usage.cost_usd,
                    "total_api_spend_usd": total_api_spend_usd(),
                    "model": args.model,
                }
            )
            failures = 0
            continue

        TRAIN_PATH.write_text(original_source, encoding="utf-8")
        if result.status == "ok":
            append_result(
                run_id,
                result.val_accuracy,
                result.test_accuracy,
                result.test_roc_auc,
                "discard",
                proposal["description"],
            )
            save_state(
                {
                    "last_status": "discard",
                    "last_run_id": run_id,
                    "last_val_accuracy": result.val_accuracy,
                    "last_test_accuracy": result.test_accuracy,
                    "last_test_roc_auc": result.test_roc_auc,
                    "last_description": proposal["description"],
                    "last_reasoning_summary": proposal["reasoning_summary"],
                    "last_api_cost_usd": usage.cost_usd,
                    "total_api_spend_usd": total_api_spend_usd(),
                    "model": args.model,
                }
            )
        else:
            append_result(run_id, 0.0, 0.0, 0.0, "crash", proposal["description"])
            save_state(
                {
                    "last_status": "crash",
                    "last_run_id": run_id,
                    "last_description": proposal["description"],
                    "last_reasoning_summary": proposal["reasoning_summary"],
                    "stderr_tail": result.stderr[-2000:],
                    "last_api_cost_usd": usage.cost_usd,
                    "total_api_spend_usd": total_api_spend_usd(),
                    "model": args.model,
                }
            )
            failures += 1
            if failures >= 3:
                raise RuntimeError("Stopping after 3 consecutive crashes. Check run.log and agent_state.json.")


if __name__ == "__main__":
    main()
