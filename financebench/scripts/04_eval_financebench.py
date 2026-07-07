#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Evaluate FinanceBench predictions.

Default is LLM-as-a-judge, matching the FinanceBench/SLIDERS style more closely
than exact match. It compares:
- question
- gold answer
- gold justification
- predicted answer
- predicted justification

Output:
  data/results/eval_judge.jsonl
  data/results/eval_summary.json
"""

import argparse
import json
import os
from pathlib import Path
from typing import Any, Dict, List

from tqdm import tqdm

from fb_common import call_chat_completion, extract_json_object, make_dir, read_jsonl, write_jsonl


JUDGE_SYSTEM = """You are a strict but fair evaluator for financial question answering.
Judge whether the predicted answer is correct compared with the gold answer.
Allow equivalent units, harmless rounding, and different wording.
Mark incorrect if the prediction has the wrong number, wrong sign, wrong unit scale, unsupported claim, or contradicts the gold answer.
Return only valid JSON.
"""

JUDGE_PROMPT = """Evaluate this FinanceBench answer.

Question:
{question}

Gold answer:
{gold_answer}

Gold justification:
{gold_justification}

Predicted answer:
{prediction}

Predicted justification:
{prediction_justification}

Return JSON only:
{{
  "is_correct": true/false,
  "verdict": "correct|incorrect",
  "reason": "brief explanation"
}}
"""


def judge_one(row: Dict[str, Any], args: argparse.Namespace) -> Dict[str, Any]:
    prompt = JUDGE_PROMPT.format(
        question=row.get("question"),
        gold_answer=row.get("gold_answer"),
        gold_justification=row.get("gold_justification"),
        prediction=row.get("prediction"),
        prediction_justification=row.get("prediction_justification"),
    )
    raw = call_chat_completion(
        prompt=prompt,
        system=JUDGE_SYSTEM,
        base_url=args.base_url,
        api_key=args.api_key,
        model=args.judge_model,
        temperature=args.temperature,
        max_tokens=args.max_tokens_judge,
        retries=args.retries,
        sleep_seconds=args.sleep_seconds,
        disable_thinking=args.disable_thinking,
    )
    obj = extract_json_object(raw)
    if not isinstance(obj, dict):
        obj = {"is_correct": False, "verdict": "incorrect", "reason": "judge returned invalid JSON", "raw": raw}
    return obj


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--predictions_path", type=str, default="data/results/predictions.jsonl")
    ap.add_argument("--out_dir", type=str, default="data/results")
    ap.add_argument("--base_url", type=str, default="http://localhost:8000/v1")
    ap.add_argument("--api_key", type=str, default=os.environ.get("OPENAI_API_KEY", "EMPTY"))
    ap.add_argument("--judge_model", type=str, default="qwen3-32B")
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--max_tokens_judge", type=int, default=800)
    ap.add_argument("--retries", type=int, default=3)
    ap.add_argument("--sleep_seconds", type=float, default=0.5)
    ap.add_argument("--disable_thinking", action="store_true")
    args = ap.parse_args()

    pred_path = Path(args.predictions_path)
    out_dir = Path(args.out_dir)
    make_dir(out_dir)

    rows = read_jsonl(pred_path)
    eval_rows: List[Dict[str, Any]] = []
    for row in tqdm(rows, desc="Judging"):
        j = judge_one(row, args)
        out = dict(row)
        out["judge_is_correct"] = bool(j.get("is_correct"))
        out["judge_verdict"] = j.get("verdict")
        out["judge_reason"] = j.get("reason")
        eval_rows.append(out)

    eval_path = out_dir / "eval_judge.jsonl"
    write_jsonl(eval_path, eval_rows)

    total = len(eval_rows)
    correct = sum(1 for r in eval_rows if r.get("judge_is_correct"))
    by_type: Dict[str, Dict[str, int]] = {}
    for r in eval_rows:
        k = str(r.get("question_type") or "unknown")
        by_type.setdefault(k, {"total": 0, "correct": 0})
        by_type[k]["total"] += 1
        by_type[k]["correct"] += int(bool(r.get("judge_is_correct")))

    summary = {
        "total": total,
        "correct": correct,
        "accuracy": correct / total if total else 0.0,
        "by_question_type": {
            k: {
                "total": v["total"],
                "correct": v["correct"],
                "accuracy": v["correct"] / v["total"] if v["total"] else 0.0,
            }
            for k, v in by_type.items()
        },
    }
    summary_path = out_dir / "eval_summary.json"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"Eval rows: {eval_path}")
    print(f"Summary: {summary_path}")


if __name__ == "__main__":
    main()
