from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

from ensi_financebench.config import get_api_key, public_snapshot, resolve_work_dir
from ensi_financebench import query_pipeline


def _add_flag(argv: list[str], enabled: bool, name: str) -> None:
    if enabled:
        argv.append(name)


def _manifest_window(path: Path, start: int, limit: int) -> tuple[int, int]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    wanted = list(range(start, start + limit))
    all_indices = [int(row.get("row_index", -1)) for row in rows]
    if len(rows) == limit and all_indices == wanted:
        return 0, limit
    if len(rows) >= start + limit and all_indices[start : start + limit] == wanted:
        return start, limit
    raise RuntimeError(
        f"{path} does not contain the configured global range [{start}, {start + limit}). "
        "Run Step 00 again with the same --start and --limit."
    )


def pipeline_argv(config: dict[str, Any], *, qa: bool) -> list[str]:
    dataset = config["dataset"]
    paths = config.get("paths", {})
    execution = config.get("execution", {})
    preprocessing = config.get("preprocessing", {})
    retrieval = config.get("retrieval", {})
    embedding = config.get("embedding", {})
    api = config.get("openai", {})
    qa_model_cfg = config["models"]["qa"]
    preprocessing_model_cfg = config["models"]["preprocessing"]
    work_dir = resolve_work_dir(config)
    data_dir = Path(paths.get("data_dir", "data/financebench")).expanduser().resolve()
    query_manifest = data_dir / "manifests" / "query_manifest.jsonl"
    global_start = int(dataset.get("start", 0))
    limit = int(dataset.get("limit", 5))

    argv = [
        "query_pipeline",
        "--data_dir", str(data_dir),
        "--work_dir", str(work_dir),
        "--document_cache_dir", str(work_dir / "document_cache"),
        "--global_start", str(global_start),
        "--base_url", str(api.get("base_url") or "https://api.openai.com/v1"),
        "--api_key", get_api_key(config),
        "--llm_model", str(qa_model_cfg["model"]),
        "--preprocessing_model", str(preprocessing_model_cfg["model"]),
        "--justification_model", str(config["models"].get("justification", qa_model_cfg)["model"]),
        "--temperature", str(qa_model_cfg.get("temperature", 0.0)),
        "--preprocessing_temperature", str(preprocessing_model_cfg.get("temperature", 0.0)),
        "--justification_temperature", str(config["models"].get("justification", qa_model_cfg).get("temperature", 0.0)),
        "--max_tokens_alias", str(preprocessing.get("max_tokens_alias", 1024)),
        "--max_tokens_tables", str(preprocessing.get("max_tokens_tables", 4096)),
        "--max_tokens_plan", str(config["models"]["qa"].get("max_tokens_plan", 2048)),
        "--max_tokens_answer", str(config["models"]["qa"].get("max_tokens_answer", 2048)),
        "--max_tokens_justification", str(config["models"]["qa"].get("max_tokens_justification", 1600)),
        "--retries", str(execution.get("application_retries", 3)),
        "--sleep_seconds", str(execution.get("retry_sleep_seconds", 2.0)),
        "--chunk_lines", str(preprocessing.get("chunk_lines", 260)),
        "--overlap_lines", str(preprocessing.get("overlap_lines", 35)),
        "--max_records_per_paragraph", str(preprocessing.get("max_records_per_paragraph", 8)),
        "--max_tokens_paragraph_records", str(preprocessing.get("max_tokens_paragraph_records", 1200)),
        "--paragraph_workers", str(preprocessing.get("paragraph_workers", 16)),
        "--embedding_model_path", str(embedding.get("model_path") or ""),
        "--embedding_batch_size", str(embedding.get("batch_size", 64)),
        "--top_k", str(retrieval.get("top_k", 12)),
    ]
    if query_manifest.is_file():
        manifest_start, manifest_limit = _manifest_window(query_manifest, global_start, limit)
        argv += [
            "--query_manifest", str(query_manifest),
            "--start", str(manifest_start),
            "--limit", str(manifest_limit),
        ]
    else:
        argv += [
            "--hf_dataset", str(dataset.get("name", "PatronusAI/financebench")),
            "--hf_config", str(dataset.get("config", "default")),
            "--hf_split", str(dataset.get("split", "train")),
            "--start", str(global_start),
            "--limit", str(limit),
        ]
    _add_flag(argv, bool(execution.get("stop_on_error", True)), "--stop_on_error")
    _add_flag(argv, bool(execution.get("resume", True)) and qa, "--skip_completed_queries")
    _add_flag(argv, not qa, "--skip_qa")
    _add_flag(argv, not preprocessing.get("paragraph_passages", True), "--no_paragraph_passages")
    _add_flag(argv, not preprocessing.get("llm_paragraph_records", True), "--no_llm_paragraph_records")
    _add_flag(argv, not preprocessing.get("llm_table_extraction", True), "--no_llm_table_extraction")
    _add_flag(argv, not embedding.get("enabled", True), "--no_embeddings")
    _add_flag(argv, not retrieval.get("planner_enabled", True), "--disable_planner")
    return argv


def run_pipeline(config: dict[str, Any], *, qa: bool) -> None:
    work_dir = resolve_work_dir(config)
    work_dir.mkdir(parents=True, exist_ok=True)
    (work_dir / "resolved_config.json").write_text(
        json.dumps(public_snapshot(config), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    old_argv = sys.argv
    try:
        sys.argv = pipeline_argv(config, qa=qa)
        query_pipeline.main()
    finally:
        sys.argv = old_argv
