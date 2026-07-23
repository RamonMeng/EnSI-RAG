from pathlib import Path

from ensi_financebench.config import load_config, with_overrides
from ensi_financebench.runner import _manifest_window, pipeline_argv
from ensi_financebench.query_pipeline import build_adapter_row, write_query_map_for_cached_document


ROOT = Path(__file__).resolve().parents[1]


def test_qa_forces_sequential_llm_pipeline(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    config = load_config(ROOT / "configs" / "financebench_openai.yaml")
    config = with_overrides(config, start=7, limit=3, work_dir=str(tmp_path / "run"))
    config["paths"]["data_dir"] = str(tmp_path / "data")
    argv = pipeline_argv(config, qa=True)
    assert "--skip_qa" not in argv
    assert argv[argv.index("--start") + 1] == "7"
    assert argv[argv.index("--limit") + 1] == "3"
    assert argv[argv.index("--llm_model") + 1] == config["models"]["qa"]["model"]


def test_offline_index_disables_qa(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    config = load_config(ROOT / "configs" / "financebench_openai.yaml")
    config = with_overrides(config, work_dir=str(tmp_path / "run"))
    config["paths"]["data_dir"] = str(tmp_path / "data")
    assert "--skip_qa" in pipeline_argv(config, qa=False)


def test_gold_answer_is_hidden_from_preprocessing_and_qa(tmp_path: Path) -> None:
    query = {
        "row_index": 4,
        "financebench_id": "fb-4",
        "question": "What was revenue?",
        "answer": "$123 million",
        "company": "Example Corp.",
    }
    assert build_adapter_row(query)["answer"] == ""
    path = write_query_map_for_cached_document(query_dir=tmp_path, query=query)
    assert '"answer": ""' in path.read_text(encoding="utf-8")
    assert "$123 million" not in path.read_text(encoding="utf-8")


def test_selected_manifest_preserves_global_indices(tmp_path: Path) -> None:
    path = tmp_path / "query_manifest.jsonl"
    path.write_text(
        '{"row_index": 20}\n{"row_index": 21}\n{"row_index": 22}\n',
        encoding="utf-8",
    )
    assert _manifest_window(path, 20, 3) == (0, 3)
