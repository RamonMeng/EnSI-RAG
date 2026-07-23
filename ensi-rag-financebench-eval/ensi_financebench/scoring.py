from __future__ import annotations

import concurrent.futures
import json
from pathlib import Path
from typing import Any, Iterable

from openai import OpenAI
from pydantic import BaseModel

from ensi_financebench.config import get_api_key, resolve_work_dir


class Evaluation(BaseModel):
    explanation: str
    correct: bool


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def _write_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def _fill(template: str, row: dict[str, Any]) -> str:
    return (
        template.replace("{{question}}", str(row.get("question", "")))
        .replace("{{gold_answer}}", str(row.get("gold_answer", "")))
        .replace("{{predicted_answer}}", str(row.get("prediction", "")))
    )


def _judge_one(
    client: OpenAI,
    *,
    row: dict[str, Any],
    prompt_name: str,
    prompt: str,
    model_cfg: dict[str, Any],
) -> dict[str, Any]:
    response = client.responses.parse(
        model=model_cfg["model"],
        input=_fill(prompt, row),
        text_format=Evaluation,
        temperature=float(model_cfg.get("temperature", 0.0)),
        max_output_tokens=int(model_cfg.get("max_output_tokens", 4096)),
        store=False,
    )
    parsed = response.output_parsed
    if parsed is None:
        raise RuntimeError(f"{prompt_name} evaluator returned no structured output")
    return {
        "correct": bool(parsed.correct),
        "explanation": parsed.explanation,
        "model": model_cfg["model"],
        "prompt": prompt_name,
        "request_id": getattr(response, "_request_id", None),
    }


def _metric(rows: list[dict[str, Any]], key: str) -> dict[str, Any]:
    correct = sum(bool(row[key]["correct"]) for row in rows)
    return {"correct": correct, "total": len(rows), "accuracy": correct / len(rows) if rows else 0.0}


def evaluate(config: dict[str, Any]) -> dict[str, Any]:
    work_dir = resolve_work_dir(config)
    predictions_path = work_dir / "predictions.jsonl"
    if not predictions_path.is_file():
        raise FileNotFoundError(f"Run QA first; missing {predictions_path}")
    rows = _read_jsonl(predictions_path)
    expected = int(config["dataset"]["limit"])
    start = int(config["dataset"].get("start", 0))
    expected_indices = list(range(start, start + expected))
    actual_indices = [int(row.get("row_index", -1)) for row in rows]
    if config.get("evaluation", {}).get("require_complete_qa", True) and (
        len(rows) != expected or actual_indices != expected_indices
    ):
        raise RuntimeError(
            f"Expected prediction row indices {expected_indices}, found {actual_indices}. "
            "Scoring was not started."
        )

    prompt_dir = Path(__file__).parent / "prompts" / "evaluators"
    prompts = {
        "soft": (prompt_dir / "soft_evaluator.prompt").read_text(encoding="utf-8"),
        "hard": (prompt_dir / "hard_evaluator.prompt").read_text(encoding="utf-8"),
    }
    api = config.get("openai", {})
    client = OpenAI(
        api_key=get_api_key(config),
        base_url=api.get("base_url") or "https://api.openai.com/v1",
        timeout=float(api.get("timeout_seconds", 180)),
        max_retries=int(api.get("max_retries", 5)),
    )
    judge_cfg = config["models"]["judge"]
    workers = int(config.get("execution", {}).get("evaluation_workers", 4))

    def run(row: dict[str, Any]) -> dict[str, Any]:
        out = dict(row)
        out["soft_evaluator"] = _judge_one(
            client, row=row, prompt_name="soft_evaluator.prompt", prompt=prompts["soft"], model_cfg=judge_cfg
        )
        if config.get("evaluation", {}).get("run_hard_judge", True):
            out["hard_evaluator"] = _judge_one(
                client, row=row, prompt_name="hard_evaluator.prompt", prompt=prompts["hard"], model_cfg=judge_cfg
            )
        return out

    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        evaluated = list(pool.map(run, rows))

    summary: dict[str, Any] = {
        "protocol": "Sliders FinanceBench",
        "note": "Sliders reports soft and hard evaluator accuracies separately.",
        "soft": _metric(evaluated, "soft_evaluator"),
    }
    if evaluated and "hard_evaluator" in evaluated[0]:
        summary["hard"] = _metric(evaluated, "hard_evaluator")

    by_type: dict[str, Any] = {}
    for question_type in sorted({str(row.get("question_type") or "unknown") for row in evaluated}):
        subset = [row for row in evaluated if str(row.get("question_type") or "unknown") == question_type]
        by_type[question_type] = {"soft": _metric(subset, "soft_evaluator")}
        if subset and "hard_evaluator" in subset[0]:
            by_type[question_type]["hard"] = _metric(subset, "hard_evaluator")
    summary["by_question_type"] = by_type

    results_dir = work_dir / "evaluation"
    _write_jsonl(results_dir / "sliders_judgments.jsonl", evaluated)
    (results_dir / "sliders_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return summary
