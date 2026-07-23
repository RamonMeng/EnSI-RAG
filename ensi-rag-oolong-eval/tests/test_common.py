from __future__ import annotations

from ensi_oolong.common import extract_labels, gold_scalar, parse_instances, task_group_name


def test_parse_instances_and_labels() -> None:
    context = """Classify each statement as correct or incorrect.

Date: Jan 1, 2024 || User: 7 || Instance: First statement
Date: Jan 2, 2024 || User: 8 || Instance: Second statement"""
    prefix, instances = parse_instances(context)
    labels = extract_labels(
        [
            prefix,
            "Give the answer as one of the labels: incorrect, correct.",
        ]
    )
    assert len(instances) == 2
    assert instances[0]["date_iso"] == "2024-01-01"
    assert instances[1]["user_id"] == "8"
    assert labels == ["incorrect", "correct"]


def test_gold_and_group_normalization() -> None:
    assert gold_scalar("['correct']") == "correct"
    assert gold_scalar(["42"]) == "42"
    assert task_group_name("COUNTING") == "counting"
    assert task_group_name("user-based") == "user"
    assert task_group_name("TimeLine") == "timeline"
