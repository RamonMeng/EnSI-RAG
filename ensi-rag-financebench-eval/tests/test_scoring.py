from ensi_financebench.scoring import _fill, _metric


def test_prompt_fill_uses_only_required_fields() -> None:
    template = "{{question}}|{{gold_answer}}|{{predicted_answer}}"
    row = {
        "question": "Q",
        "gold_answer": "G",
        "prediction": "P",
        "gold_justification": "must not appear",
        "prediction_justification": "must not appear",
    }
    assert _fill(template, row) == "Q|G|P"


def test_accuracy_metric() -> None:
    rows = [{"soft": {"correct": True}}, {"soft": {"correct": False}}]
    assert _metric(rows, "soft") == {"correct": 1, "total": 2, "accuracy": 0.5}
