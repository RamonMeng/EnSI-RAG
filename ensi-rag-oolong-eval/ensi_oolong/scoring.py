from __future__ import annotations

import re
from collections import defaultdict
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from ensi_oolong.common import is_numeric_question, task_group_name
from ensi_oolong.openai_client import OpenAIResponsesClient

PROMPTS_DIR = Path(__file__).parent / "prompts" / "evaluators"


def render_sliders_prompt(name: str, **values: Any) -> tuple[str, str]:
    """Render an unmodified vendored Sliders evaluator prompt.

    Sliders' prompt loader maps the text after ``# instruction`` to a system
    message and the text after ``# input`` to a human message. This function
    follows the same split and only substitutes the three template variables.
    """
    template = (PROMPTS_DIR / name).read_text(encoding="utf-8")
    instruction_marker = "# instruction\n"
    input_marker = "\n# input\n"
    if not template.startswith(instruction_marker) or input_marker not in template:
        raise ValueError(f"Invalid Sliders evaluator prompt: {name}")
    system, user = template[len(instruction_marker) :].split(input_marker, maxsplit=1)
    for key, value in values.items():
        user = user.replace("{{" + key + "}}", str(value))
    return system.strip(), user.strip()


class JudgeEvaluation(BaseModel):
    model_config = ConfigDict(extra="forbid")

    explanation: str
    correct: bool


class NumericExtraction(BaseModel):
    model_config = ConfigDict(extra="forbid")

    extracted_value: str | None = Field(
        description=(
            "Final numeric value as a string without units or commentary; "
            "null when no numeric answer is present."
        )
    )


def normalize_numeric_value(value: str | int | float) -> int:
    """Match Sliders' integer normalization behavior."""
    if value is None:
        raise ValueError("Cannot normalize a null numeric value.")
    if isinstance(value, (int, float)):
        return int(value)

    sanitized = str(value).strip()
    if not sanitized:
        raise ValueError("Encountered empty numeric value.")
    sanitized = sanitized.replace(",", "").replace(" ", "").replace("%", "")
    try:
        return int(sanitized)
    except ValueError:
        pass
    try:
        return int(Decimal(sanitized))
    except (InvalidOperation, ValueError):
        match = re.search(r"-?\d+", sanitized)
        if match:
            return int(match.group(0))
    raise ValueError(f"Unable to parse numeric value from {value!r}.")


def score_numeric_values(gold: str | int | float, predicted: str | int | float) -> dict[str, Any]:
    predicted_numeric = normalize_numeric_value(predicted)
    gold_numeric = normalize_numeric_value(gold)
    absolute_error = abs(gold_numeric - predicted_numeric)
    score = 0.75**absolute_error
    return {
        "score": score,
        "predicted_numeric": predicted_numeric,
        "gold_numeric": gold_numeric,
        "absolute_error": absolute_error,
        "scoring_rule": "score = 0.75 ** |gold - predicted|",
    }


def evaluate_prediction(
    client: OpenAIResponsesClient,
    prediction: dict[str, Any],
    *,
    run_hard_judge: bool = True,
) -> dict[str, Any]:
    row = prediction.get("row", prediction)
    question = str(prediction.get("evaluation_question") or row.get("question", ""))
    gold_answer = row.get("answer")
    predicted_answer = str(prediction.get("predicted_answer", ""))
    output = dict(prediction)

    soft_system, soft_user = render_sliders_prompt(
        "soft_evaluator.prompt",
        question=question,
        gold_answer=gold_answer,
        predicted_answer=predicted_answer,
    )
    soft_judge = client.structured(
        "judge",
        JudgeEvaluation,
        system=soft_system,
        user=soft_user,
        metadata={"stage": "oolong_soft_evaluator", "query_id": str(row.get("id", ""))},
    )
    output["soft_evaluation"] = soft_judge.model_dump()

    if run_hard_judge:
        hard_system, hard_user = render_sliders_prompt(
            "hard_evaluator.prompt",
            question=question,
            gold_answer=gold_answer,
            predicted_answer=predicted_answer,
        )
        hard_judge = client.structured(
            "judge",
            JudgeEvaluation,
            system=hard_system,
            user=hard_user,
            metadata={"stage": "oolong_hard_evaluator", "query_id": str(row.get("id", ""))},
        )
        output["hard_evaluation"] = hard_judge.model_dump()

    if is_numeric_question(row):
        numeric_system, numeric_user = render_sliders_prompt(
            "numeric_extractor.prompt",
            question=question,
            predicted_answer=predicted_answer,
        )
        extracted = client.structured(
            "numeric_extractor",
            NumericExtraction,
            system=numeric_system,
            user=numeric_user,
            metadata={"stage": "oolong_numeric_extraction", "query_id": str(row.get("id", ""))},
        )
        if extracted.extracted_value is None:
            output.update(
                {
                    "main_score": 0.0,
                    "score_method": "sliders_numeric",
                    "evaluation_error": "No numeric value extracted from predicted answer.",
                    "numeric_extraction": extracted.model_dump(),
                }
            )
        else:
            try:
                numeric = score_numeric_values(gold_answer, extracted.extracted_value)
                output.update(
                    {
                        "main_score": numeric["score"],
                        "score_method": "sliders_numeric",
                        "numeric_extraction": extracted.model_dump(),
                        "numeric_evaluation": numeric,
                    }
                )
            except ValueError as exc:
                output.update(
                    {
                        "main_score": 0.0,
                        "score_method": "sliders_numeric",
                        "evaluation_error": str(exc),
                        "numeric_extraction": extracted.model_dump(),
                    }
                )
    else:
        output.update(
            {
                "main_score": 1.0 if soft_judge.correct else 0.0,
                "score_method": "sliders_soft_llm_judge",
            }
        )

    output["is_numeric_question"] = is_numeric_question(row)
    output["task_group_normalized"] = task_group_name(row.get("task_group"))
    output["evaluator_prompt_source"] = "stanford-oval/sliders@b66094d"
    return output


def _aggregate(rows: list[dict[str, Any]]) -> dict[str, Any]:
    if not rows:
        return {
            "n": 0,
            "accuracy": None,
            "accuracy_percent": None,
            "score_sum": 0.0,
        }
    score_sum = sum(float(row.get("main_score", 0.0)) for row in rows)
    accuracy = score_sum / len(rows)
    return {
        "n": len(rows),
        "accuracy": accuracy,
        "accuracy_percent": accuracy * 100.0,
        "score_sum": score_sum,
    }


def compute_metrics(
    rows: list[dict[str, Any]],
    expected_groups: list[str] | None = None,
) -> dict[str, Any]:
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    numeric: list[dict[str, Any]] = []
    non_numeric: list[dict[str, Any]] = []
    for row in rows:
        groups[task_group_name(row.get("task_group_normalized") or row.get("task_group"))].append(row)
        (numeric if row.get("is_numeric_question") else non_numeric).append(row)

    group_names = list(expected_groups or [])
    for name in sorted(groups):
        if name not in group_names:
            group_names.append(name)

    overall = _aggregate(rows)
    return {
        "protocol": "sliders",
        "primary_metric": "accuracy",
        "accuracy": overall["accuracy"],
        "accuracy_percent": overall["accuracy_percent"],
        "num_queries": overall["n"],
        "score_sum": overall["score_sum"],
        "soft_non_numeric": _aggregate(non_numeric),
        "numeric_deviation_aware": _aggregate(numeric),
        "by_task_group": {name: _aggregate(groups.get(name, [])) for name in group_names},
        "failed_evaluations": sum(bool(row.get("evaluation_error")) for row in rows),
        "scoring_definition": {
            "non_numeric": "Soft LLM judge correctness (0 or 1).",
            "numeric": "0.75 ** absolute_error after LLM numeric extraction.",
            "overall": "Arithmetic mean of per-query scores.",
        },
    }


def metrics_markdown(metrics: dict[str, Any]) -> str:
    accuracy = metrics.get("accuracy_percent")
    overall = "N/A" if accuracy is None else f"{accuracy:.2f}%"
    lines = [
        "# OOLONG evaluation results",
        "",
        "- Protocol: Sliders-compatible",
        f"- Overall accuracy: **{overall}**",
        f"- Number of queries: {metrics.get('num_queries', 0)}",
        f"- Failed evaluations: {metrics.get('failed_evaluations', 0)}",
        "",
        "## Accuracy by task group",
        "",
        "| Task group | N | Accuracy |",
        "|---|---:|---:|",
    ]
    for name, values in metrics.get("by_task_group", {}).items():
        percent = values.get("accuracy_percent")
        rendered = "N/A" if percent is None else f"{percent:.2f}%"
        lines.append(f"| {name} | {values.get('n', 0)} | {rendered} |")
    lines.extend(
        [
            "",
            "Numeric questions use `0.75 ** |gold - predicted|`; "
            "non-numeric questions use the Sliders soft LLM judge.",
            "",
        ]
    )
    return "\n".join(lines)
