from __future__ import annotations

import pytest

from ensi_oolong.scoring import compute_metrics, normalize_numeric_value, score_numeric_values


def test_sliders_numeric_rule() -> None:
    assert normalize_numeric_value("Answer: 1,004") == 1004
    result = score_numeric_values("['10']", "12")
    assert result["absolute_error"] == 2
    assert result["score"] == pytest.approx(0.75**2)


def test_combined_and_task_group_accuracy() -> None:
    rows = [
        {
            "main_score": 1.0,
            "task_group_normalized": "counting",
            "is_numeric_question": False,
        },
        {
            "main_score": 0.75,
            "task_group_normalized": "counting",
            "is_numeric_question": True,
        },
        {
            "main_score": 0.0,
            "task_group_normalized": "user",
            "is_numeric_question": False,
        },
        {
            "main_score": 1.0,
            "task_group_normalized": "timeline",
            "is_numeric_question": False,
        },
    ]
    metrics = compute_metrics(rows, expected_groups=["counting", "user", "timeline"])
    assert metrics["accuracy"] == pytest.approx(0.6875)
    assert metrics["by_task_group"]["counting"]["accuracy"] == pytest.approx(0.875)
    assert metrics["by_task_group"]["user"]["accuracy"] == 0.0
    assert metrics["by_task_group"]["timeline"]["accuracy"] == 1.0
