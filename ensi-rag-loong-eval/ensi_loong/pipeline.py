from __future__ import annotations

import re
import shutil
import traceback
from pathlib import Path
from typing import Any, Optional

from .config import openai_api_key, resolve_path
from .core import (
    financial_passages,
    financial_records,
    legal_passages,
    legal_records,
    paper_passages,
    paper_records,
    qa_engine,
)
from .io_utils import read_json, read_jsonl, write_json, write_jsonl

SCORING_FIELDS = {
    "gold_answer",
    "exact_match",
    "raw_exact_match",
    "json_exact_ordered",
    "json_exact_unordered",
    "comparison_type",
    "financial_numeric_match",
}


def _safe_id(row: dict[str, Any]) -> str:
    raw = str(row.get("id") or row.get("question_id") or "query")
    slug = re.sub(r"[^A-Za-z0-9._-]+", "_", raw).strip("._")
    return (slug or "query")[:80]


def _sanitize_for_qa(row: dict[str, Any]) -> dict[str, Any]:
    clean = dict(row)
    for key in ("answer", "gold_answer", "reference_answer", "eval_response"):
        if key in clean:
            clean[key] = ""
    clean.pop("generate_response", None)
    return clean


def _domain(row: dict[str, Any]) -> str:
    domain = str(row.get("type", "")).strip().lower()
    if domain not in {"paper", "legal", "financial"}:
        raise ValueError(f"Unsupported Loong domain: {domain!r}")
    return domain


def _build_query_artifacts(
    *,
    row: dict[str, Any],
    query_dir: Path,
    config: dict[str, Any],
    api_key: str,
) -> tuple[str, Path, Path]:
    domain = _domain(row)
    isolated_input = query_dir / "private_input" / "query_without_gold.jsonl"
    write_jsonl(isolated_input, [_sanitize_for_qa(row)])
    passages_dir = query_dir / "passages"
    records_dir = query_dir / "records"
    data = config["data"]
    preprocessing = config["models"]["preprocessing"]
    api = config["openai"]

    if domain == "paper":
        paper_passages.build_loong_paper_passages(
            loong_path=str(isolated_input),
            doc_dir=str(resolve_path(config, data["paper_doc_dir"])),
            output_dir=str(passages_dir),
            start_paper_query=0,
            limit_paper_queries=1,
            use_llm_reference_extraction=bool(
                config["preprocessing"]["paper"].get(
                    "use_llm_reference_extraction", False
                )
            ),
            base_url=str(api["base_url"]),
            api_key=api_key,
            llm_model=str(preprocessing["model"]),
            llm_temperature=float(preprocessing.get("temperature", 0.0)),
            retries=int(api.get("retries", 3)),
            sleep_seconds=float(api.get("retry_sleep_seconds", 2.0)),
        )
        records_path, _ = paper_records.build_paper_records(
            passages_path=str(passages_dir / "passages.jsonl"),
            output_dir=str(records_dir),
        )
    elif domain == "legal":
        legal_passages.build_loong_legal_passages(
            loong_path=str(isolated_input),
            legal_json_path=str(resolve_path(config, data["legal_json"])),
            output_dir=str(passages_dir),
            start_legal_query=0,
            limit_legal_queries=1,
            content_chars=int(
                config["preprocessing"]["legal"].get("content_chars", 0)
            ),
        )
        legal_records.build_legal_records(
            passages_path=str(passages_dir / "passages.jsonl"),
            output_dir=str(records_dir),
        )
        records_path = str(records_dir / "records.jsonl")
    else:
        fp = config["preprocessing"]["financial"]
        financial_passages.build_loong_financial_passages(
            loong_path=str(isolated_input),
            doc_dir=str(resolve_path(config, data["financial_doc_dir"])),
            output_dir=str(passages_dir),
            start_financial_query=0,
            limit_financial_queries=1,
            base_url=str(api["base_url"]),
            api_key=api_key,
            llm_model=str(preprocessing["model"]),
            temperature=float(preprocessing.get("temperature", 0.0)),
            max_tokens_alias=int(fp.get("max_tokens_alias", 1024)),
            max_tokens_tables=int(fp.get("max_tokens_tables", 4096)),
            retries=int(api.get("retries", 3)),
            sleep_seconds=float(api.get("retry_sleep_seconds", 2.0)),
            chunk_lines=int(fp.get("chunk_lines", 260)),
            overlap_lines=int(fp.get("overlap_lines", 35)),
            use_llm=bool(fp.get("use_llm", True)),
            resume=False,
        )
        records_path, _ = financial_records.build_financial_records(
            passages_path=str(passages_dir / "passages.jsonl"),
            output_dir=str(records_dir),
        )

    return domain, passages_dir / "query_passage_map.jsonl", Path(records_path)


def _answer_one(
    *,
    row: dict[str, Any],
    query_dir: Path,
    config: dict[str, Any],
    api_key: str,
) -> dict[str, Any]:
    domain, query_map_path, records_path = _build_query_artifacts(
        row=row, query_dir=query_dir, config=config, api_key=api_key
    )
    query_maps = read_jsonl(query_map_path)
    if len(query_maps) != 1:
        raise RuntimeError(
            f"Query isolation violation: expected one query map, found {len(query_maps)}."
        )
    qa = config["qa"]
    answer_model = config["models"]["answer"]
    embedding = config["embedding"]
    retriever = qa_engine.UnifiedRetriever(
        str(records_path),
        embedding_model_path=str(
            resolve_path(config, embedding["model_path"])
            if embedding.get("model_path")
            else ""
        ),
        embedding_batch_size=int(embedding.get("batch_size", 64)),
        use_embeddings=bool(embedding.get("enabled", True)),
    )
    llm = qa_engine.LLMClient(
        base_url=str(config["openai"]["base_url"]),
        api_key=api_key,
        model=str(answer_model["model"]),
        temperature=float(answer_model.get("temperature", 0.0)),
        retries=int(config["openai"].get("retries", 3)),
        sleep_seconds=float(config["openai"].get("retry_sleep_seconds", 2.0)),
        disable_thinking=False,
    )
    result = qa_engine.run_single_query(
        query_maps[0],
        dataset_type=domain,
        retriever=retriever,
        llm=llm,
        top_k=int(qa.get("top_k", 12)),
        max_tokens_plan=int(qa.get("max_tokens_plan", 2048)),
        max_tokens_answer=int(qa.get("max_tokens_answer", 2048)),
        disable_planner=bool(qa.get("disable_planner", False)),
        force_llm_answer=bool(qa.get("force_llm_answer", True)),
    )
    for key in SCORING_FIELDS:
        result.pop(key, None)
    result["source_row_index"] = row["_ensi"]["source_row_index"]
    result["execution_index"] = row["_ensi"]["execution_index"]
    result["domain_bucket"] = row["_ensi"]["domain_bucket"]
    result["level"] = row["level"]
    result["set"] = row["set"]
    result["language"] = row["language"]
    result["status"] = "completed"
    return result


def rebuild_official_predictions(
    manifest_path: Path, run_root: Path, require_complete: bool
) -> tuple[Path, dict[str, Any]]:
    manifest = read_jsonl(manifest_path)
    outputs: list[dict[str, Any]] = []
    completed: list[int] = []
    failed: list[int] = []
    missing: list[int] = []
    for row in manifest:
        index = int(row["_ensi"]["execution_index"])
        query_dir = run_root / "queries" / f"query_{index:04d}_{_safe_id(row)}"
        final_path = query_dir / "final.json"
        error_path = query_dir / "error.json"
        if final_path.exists():
            trace = read_json(final_path)
            official = {key: value for key, value in row.items() if key != "_ensi"}
            official["generate_response"] = trace["final_answer"]
            outputs.append(official)
            completed.append(index)
        elif error_path.exists():
            failed.append(index)
        else:
            missing.append(index)
    if require_complete and (failed or missing):
        raise RuntimeError(
            f"Official export is incomplete: {len(failed)} failed, {len(missing)} not run."
        )
    output_path = run_root / "official_predictions.jsonl"
    write_jsonl(output_path, outputs)
    summary = {
        "selected": len(manifest),
        "completed": len(completed),
        "failed": failed,
        "not_run": missing,
        "official_predictions": str(output_path),
        "ready_for_official_scoring": not failed and not missing,
        "note": "No score is computed in this repository. Use the official Loong evaluator.",
    }
    write_json(run_root / "run_summary.json", summary)
    return output_path, summary


def run_qa(
    config: dict[str, Any],
    *,
    start_query: int = 0,
    num_queries: Optional[int] = None,
    force: bool = False,
    continue_on_error: Optional[bool] = None,
) -> dict[str, Any]:
    run_root = resolve_path(config, config["output"]["run_root"])
    manifest_path = run_root / "selected_queries.jsonl"
    if not manifest_path.exists():
        raise FileNotFoundError(
            f"{manifest_path} does not exist. Run 00_select_loong_queries.py first."
        )
    manifest = read_jsonl(manifest_path)
    if start_query < 0:
        raise ValueError("--start-query must be non-negative.")
    stop = len(manifest) if num_queries is None else start_query + num_queries
    selected = manifest[start_query:stop]
    api_key = openai_api_key(config)
    if continue_on_error is None:
        continue_on_error = bool(config["runtime"].get("continue_on_error", False))

    for row in selected:
        index = int(row["_ensi"]["execution_index"])
        query_dir = run_root / "queries" / f"query_{index:04d}_{_safe_id(row)}"
        final_path = query_dir / "final.json"
        if final_path.exists() and not force:
            print(f"[{index + 1}/{len(manifest)}] already complete; skipping")
            continue
        if force and query_dir.exists():
            shutil.rmtree(query_dir)
        query_dir.mkdir(parents=True, exist_ok=True)
        print(
            f"[{index + 1}/{len(manifest)}] preprocess -> records -> retrieval -> LLM answer "
            f"({row['_ensi']['domain_bucket']}, level={row['level']}, set={row['set']})"
        )
        try:
            result = _answer_one(
                row=row, query_dir=query_dir, config=config, api_key=api_key
            )
            write_json(final_path, result)
            error_path = query_dir / "error.json"
            if error_path.exists():
                error_path.unlink()
            print(f"[{index + 1}/{len(manifest)}] saved final answer")
        except Exception as exc:
            write_json(
                query_dir / "error.json",
                {
                    "status": "failed",
                    "execution_index": index,
                    "error": str(exc),
                    "traceback": traceback.format_exc(),
                },
            )
            rebuild_official_predictions(manifest_path, run_root, require_complete=False)
            if not continue_on_error:
                raise
            print(f"[{index + 1}/{len(manifest)}] FAILED: {exc}")
        rebuild_official_predictions(manifest_path, run_root, require_complete=False)

    _, summary = rebuild_official_predictions(
        manifest_path, run_root, require_complete=False
    )
    return summary
