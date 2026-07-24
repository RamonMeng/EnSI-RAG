from ensi_loong.io_utils import read_jsonl, write_json, write_jsonl
from ensi_loong.pipeline import _sanitize_for_qa, rebuild_official_predictions


def test_private_query_removes_gold_fields() -> None:
    source = {
        "answer": "gold",
        "gold_answer": "gold",
        "reference_answer": "gold",
        "eval_response": "judge",
        "generate_response": "old",
        "question": "q",
    }
    private = _sanitize_for_qa(source)
    assert private["question"] == "q"
    assert private["answer"] == ""
    assert private["gold_answer"] == ""
    assert private["reference_answer"] == ""
    assert private["eval_response"] == ""
    assert "generate_response" not in private


def test_official_export_preserves_original_row_and_adds_prediction(tmp_path) -> None:
    row = {
        "id": "sample",
        "level": 1,
        "set": 2,
        "type": "paper",
        "language": "en",
        "question": "q",
        "instruction": "i",
        "prompt_template": "{question}",
        "answer": "gold",
        "_ensi": {
            "execution_index": 0,
            "source_row_index": 11,
            "domain_bucket": "paper_en",
        },
    }
    manifest = tmp_path / "selected_queries.jsonl"
    write_jsonl(manifest, [row])
    query_dir = tmp_path / "queries" / "query_0000_sample"
    write_json(query_dir / "final.json", {"final_answer": "prediction"})

    output, summary = rebuild_official_predictions(
        manifest, tmp_path, require_complete=True
    )
    exported = read_jsonl(output)
    assert summary["ready_for_official_scoring"] is True
    assert exported == [
        {
            "id": "sample",
            "level": 1,
            "set": 2,
            "type": "paper",
            "language": "en",
            "question": "q",
            "instruction": "i",
            "prompt_template": "{question}",
            "answer": "gold",
            "generate_response": "prediction",
        }
    ]
