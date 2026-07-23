from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from ensi_oolong.common import load_jsonl, read_json, write_jsonl
from ensi_oolong.scoring import JudgeEvaluation, NumericExtraction
from ensi_oolong.steps import (
    ClassificationBatch,
    ClassificationItem,
    run_querywise_qa,
    step4_score,
)


class FakeOpenAIClient:
    events: list[str] = []

    def __init__(self, _config):
        pass

    def structured(self, stage_name, schema, *, system, user, metadata=None):
        self.events.append(stage_name)
        if stage_name == "record_extractor":
            payload_text = re.search(r"INSTANCES:\n(.*?)\n\nReturn", user, re.S).group(1)
            payload = json.loads(payload_text)
            return ClassificationBatch(
                items=[ClassificationItem(id=item["id"], label="correct", confidence=1.0) for item in payload]
            )
        if stage_name == "numeric_extractor":
            return NumericExtraction(extracted_value="2")
        if stage_name == "judge":
            return JudgeEvaluation(explanation="Matches the gold answer.", correct=True)
        raise AssertionError((stage_name, schema, system, metadata))

    def text(self, stage_name, *, system, user, metadata=None):
        self.events.append(stage_name)
        assert stage_name == "answer"
        if "ANSWER_TYPE.NUMERIC" in user:
            return "Answer: 2"
        return "Label: correct"


def test_complete_pipeline_with_fake_openai(tmp_path: Path, monkeypatch) -> None:
    FakeOpenAIClient.events = []
    source = tmp_path / "source.jsonl"
    context = """Classify each instance as correct or incorrect.

Date: Jan 1, 2024 || User: 7 || Instance: First statement
Date: Jan 2, 2024 || User: 8 || Instance: Second statement"""
    rows = [
        {
            "id": 10,
            "context_len": 262144,
            "dataset": "fixture",
            "context_window_id": 99,
            "context_window_text": context,
            "question": "Which label is most common? Labels: incorrect, correct.",
            "task_group": "counting",
            "task": "TASK_TYPE.MOST_FREQ",
            "answer": "['correct']",
            "answer_type": "ANSWER_TYPE.LABEL",
        },
        {
            "id": 11,
            "context_len": 262144,
            "dataset": "fixture",
            "context_window_id": 99,
            "context_window_text": context,
            "question": "Which label is most common for User 7? Labels: incorrect, correct.",
            "task_group": "user",
            "task": "TASK_TYPE.USER",
            "answer": "['correct']",
            "answer_type": "ANSWER_TYPE.LABEL",
        },
        {
            "id": 12,
            "context_len": 262144,
            "dataset": "fixture",
            "context_window_id": 99,
            "context_window_text": context,
            "question": "How many instances occur in the timeline?",
            "task_group": "timeline",
            "task": "TASK_TYPE.TIMELINE",
            "answer": "['2']",
            "answer_type": "ANSWER_TYPE.NUMERIC",
        },
    ]
    source.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    config = {
        "dataset": {
            "local_jsonl": str(source),
            "name": "fixture",
            "split": "test",
            "context_len": 262144,
            "start": 0,
            "limit": 3,
        },
        "paths": {"work_dir": str(tmp_path / "run")},
        "models": {
            name: {"model": "fake", "max_output_tokens": 128}
            for name in ("record_extractor", "answer", "judge", "numeric_extractor")
        },
        "execution": {
            "query_order": "sequential",
            "record_batch_size": 2,
            "record_workers": 2,
            "evaluation_workers": 2,
            "application_retries": 0,
            "resume": True,
            "fail_on_empty_label": True,
        },
        "evaluation": {
            "require_complete_qa": True,
            "run_hard_judge": True,
            "report_task_groups": ["counting", "user", "timeline"],
        },
        "embedding": {"retrieval_strategy": "all_records"},
    }
    monkeypatch.setattr("ensi_oolong.steps.OpenAIResponsesClient", FakeOpenAIClient)

    predictions_path = run_querywise_qa(config)
    assert FakeOpenAIClient.events == [
        "record_extractor",
        "answer",
        "record_extractor",
        "answer",
        "record_extractor",
        "answer",
    ]
    assert not (tmp_path / "run" / "metrics.json").exists()
    predictions = load_jsonl(predictions_path)
    assert all(row["qa_execution_mode"] == "strict_querywise" for row in predictions)
    for index in range(3):
        query_dir = tmp_path / "run" / "query_runs" / f"query_{index:06d}"
        assert (query_dir / "passages.jsonl").exists()
        assert (query_dir / "records.jsonl").exists()

    write_jsonl(predictions_path, predictions[:-1])
    with pytest.raises(RuntimeError, match="QA is incomplete"):
        step4_score(config)
    write_jsonl(predictions_path, predictions)

    metrics_path = step4_score(config)

    metrics = read_json(metrics_path)
    scored = load_jsonl(tmp_path / "run" / "scored_predictions.jsonl")
    assert metrics["accuracy"] == 1.0
    assert metrics["num_queries"] == 3
    assert metrics["by_task_group"]["counting"]["accuracy"] == 1.0
    assert metrics["by_task_group"]["user"]["accuracy"] == 1.0
    assert metrics["by_task_group"]["timeline"]["accuracy"] == 1.0
    assert all("soft_evaluation" in row for row in scored)
    assert all("hard_evaluation" in row for row in scored)
