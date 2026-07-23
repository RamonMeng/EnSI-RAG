from __future__ import annotations

import json
from pathlib import Path

from ensi_oolong.common import load_jsonl
from ensi_oolong.steps import step0_download


def test_start_and_limit_apply_after_filters(tmp_path: Path) -> None:
    source = tmp_path / "source.jsonl"
    rows = [
        {"id": 0, "context_len": 1024, "task_group": "counting"},
        {"id": 1, "context_len": 262144, "task_group": "counting"},
        {"id": 2, "context_len": 262144, "task_group": "user"},
        {"id": 3, "context_len": 262144, "task_group": "timeline"},
    ]
    source.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    config = {
        "dataset": {
            "local_jsonl": str(source),
            "name": "fixture",
            "split": "test",
            "context_len": 262144,
            "start": 1,
            "limit": 2,
        },
        "paths": {"work_dir": str(tmp_path / "run")},
        "models": {
            name: {"model": "fixture"}
            for name in ("record_extractor", "answer", "judge", "numeric_extractor")
        },
        "execution": {
            "record_batch_size": 1,
            "record_workers": 1,
            "answer_workers": 1,
            "evaluation_workers": 1,
        },
        "embedding": {"retrieval_strategy": "all_records"},
    }
    output = step0_download(config)
    selected = load_jsonl(output)
    assert [row["id"] for row in selected] == [2, 3]
    assert [row["selected_query_index"] for row in selected] == [1, 2]
    assert [row["source_split_index"] for row in selected] == [2, 3]
