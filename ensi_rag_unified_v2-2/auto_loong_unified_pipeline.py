from __future__ import annotations

import argparse
import os
from typing import Optional

from build_loong_financial_passages import (
    DEFAULT_API_KEY as FIN_DEFAULT_API_KEY,
    DEFAULT_BASE_URL as FIN_DEFAULT_BASE_URL,
    DEFAULT_DOC_DIR as FIN_DEFAULT_DOC_DIR,
    DEFAULT_LLM_MODEL as FIN_DEFAULT_LLM_MODEL,
    DEFAULT_LOONG_PATH as FIN_DEFAULT_LOONG_PATH,
    build_loong_financial_passages,
)
from build_loong_financial_records import build_financial_records
from build_loong_legal_passages import (
    DEFAULT_LEGAL_JSON_PATH,
    DEFAULT_LOONG_PATH as LEGAL_DEFAULT_LOONG_PATH,
    build_loong_legal_passages,
)
from build_loong_legal_records import build_legal_records
from build_loong_paper_passages import (
    DEFAULT_DOC_DIR as PAPER_DEFAULT_DOC_DIR,
    DEFAULT_LOONG_PATH as PAPER_DEFAULT_LOONG_PATH,
    build_loong_paper_passages,
)
from build_loong_paper_records import build_paper_records
from run_loong_unified_qa import DEFAULT_EMBEDDING_MODEL_PATH, run_eval


def resolve_default_loong_path(dataset_type: str) -> str:
    if dataset_type == "financial":
        return FIN_DEFAULT_LOONG_PATH
    if dataset_type == "legal":
        return LEGAL_DEFAULT_LOONG_PATH
    return PAPER_DEFAULT_LOONG_PATH


def resolve_default_doc_dir(dataset_type: str) -> Optional[str]:
    if dataset_type == "financial":
        return FIN_DEFAULT_DOC_DIR
    if dataset_type == "paper":
        return PAPER_DEFAULT_DOC_DIR
    return None


def main() -> None:
    parser = argparse.ArgumentParser(
        description="One-command Loong EnSI-RAG pipeline: dataset-specific passage/record build + unified retrieval/QA."
    )
    parser.add_argument("--dataset_type", choices=["paper", "legal", "financial"], required=True)
    parser.add_argument("--loong_path", type=str, default=None)
    parser.add_argument("--doc_dir", type=str, default=None, help="Required for paper/financial; ignored for legal.")
    parser.add_argument("--legal_json_path", type=str, default=DEFAULT_LEGAL_JSON_PATH)
    parser.add_argument("--work_dir", type=str, default=None)
    parser.add_argument("--results_dir", type=str, default=None)

    # Generic query-range controls. The selected range is interpreted within each dataset type.
    parser.add_argument("--start_query", type=int, default=0)
    parser.add_argument("--limit_queries", type=int, default=5)

    parser.add_argument("--skip_passage_build", action="store_true")
    parser.add_argument("--skip_record_build", action="store_true")
    parser.add_argument("--skip_qa", action="store_true")
    parser.add_argument("--skip_existing_results", action="store_true")

    # LLM options shared by passage extraction/planning/final QA.
    parser.add_argument("--base_url", type=str, default=FIN_DEFAULT_BASE_URL)
    parser.add_argument("--api_key", type=str, default=FIN_DEFAULT_API_KEY)
    parser.add_argument("--llm_model", type=str, default=FIN_DEFAULT_LLM_MODEL)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--max_tokens_alias", type=int, default=1024)
    parser.add_argument("--max_tokens_tables", type=int, default=4096)
    parser.add_argument("--max_tokens_plan", type=int, default=2048)
    parser.add_argument("--max_tokens_answer", type=int, default=2048)
    parser.add_argument("--retries", type=int, default=3)
    parser.add_argument("--sleep_seconds", type=float, default=2.0)
    parser.add_argument("--disable_thinking", action="store_true")

    # Dataset-specific build switches.
    parser.add_argument("--use_llm_reference_extraction", action="store_true", help="Paper only: use LLM fallback to locate References section.")
    parser.add_argument("--no_llm_table_extraction", action="store_true", help="Financial only: disable LLM table extraction and use heuristics/debug fallback.")
    parser.add_argument("--no_resume_passage_build", action="store_true", help="Financial only: rebuild passage files from scratch.")
    parser.add_argument("--chunk_lines", type=int, default=260, help="Financial table-extraction chunk size.")
    parser.add_argument("--overlap_lines", type=int, default=35, help="Financial table-extraction chunk overlap.")
    parser.add_argument("--content_chars", type=int, default=0, help="Legal only: 0 keeps content coarse/off in passage text; nonzero appends full content block.")

    # Unified retrieval/QA options.
    parser.add_argument("--embedding_model_path", type=str, default=DEFAULT_EMBEDDING_MODEL_PATH)
    parser.add_argument("--embedding_batch_size", type=int, default=64)
    parser.add_argument("--no_embeddings", action="store_true")
    parser.add_argument("--disable_planner", action="store_true", help="Use heuristic retrieval items instead of the generic LLM planner.")
    parser.add_argument("--top_k", type=int, default=12)
    args = parser.parse_args()

    dataset_type = args.dataset_type
    loong_path = args.loong_path or resolve_default_loong_path(dataset_type)
    doc_dir = args.doc_dir or resolve_default_doc_dir(dataset_type)
    work_dir = args.work_dir or os.path.join("data", f"loong_{dataset_type}_unified")
    os.makedirs(work_dir, exist_ok=True)

    passages_path = os.path.join(work_dir, "passages.jsonl")
    query_map_path = os.path.join(work_dir, "query_passage_map.jsonl")
    records_dir = os.path.join(work_dir, "records")
    records_path = os.path.join(records_dir, "records.jsonl")
    results_dir = args.results_dir or os.path.join(work_dir, f"results_q{args.start_query}_{args.start_query + args.limit_queries}")

    print("=" * 90)
    print("Loong EnSI-RAG unified pipeline")
    print(f"Dataset type: {dataset_type}")
    print(f"Loong path: {loong_path}")
    if doc_dir:
        print(f"Document dir: {doc_dir}")
    if dataset_type == "legal":
        print(f"Legal metadata path: {args.legal_json_path}")
    print(f"Selected {dataset_type} query range: start={args.start_query}, limit={args.limit_queries}")
    print(f"Work dir: {work_dir}")
    print("Build policy: passage + property extraction are dataset-specific")
    print("QA policy: retrieval + final generation use run_loong_unified_qa.py for every dataset")
    print("Record schema: [entity][entity_type][property|relation|aspect: value] -> passage_id")
    print("=" * 90)

    if not args.skip_passage_build:
        print("\n[1/3] Building dataset-specific passages...")
        if dataset_type == "paper":
            if not doc_dir:
                raise ValueError("--doc_dir is required for paper")
            build_loong_paper_passages(
                loong_path=loong_path,
                doc_dir=doc_dir,
                output_dir=work_dir,
                start_paper_query=args.start_query,
                limit_paper_queries=args.limit_queries,
                use_llm_reference_extraction=args.use_llm_reference_extraction,
                base_url=args.base_url,
                api_key=args.api_key,
                llm_model=args.llm_model,
                llm_temperature=args.temperature,
                retries=args.retries,
                sleep_seconds=args.sleep_seconds,
                disable_thinking=args.disable_thinking,
            )
        elif dataset_type == "financial":
            if not doc_dir:
                raise ValueError("--doc_dir is required for financial")
            build_loong_financial_passages(
                loong_path=loong_path,
                doc_dir=doc_dir,
                output_dir=work_dir,
                start_financial_query=args.start_query,
                limit_financial_queries=args.limit_queries,
                base_url=args.base_url,
                api_key=args.api_key,
                llm_model=args.llm_model,
                temperature=args.temperature,
                max_tokens_alias=args.max_tokens_alias,
                max_tokens_tables=args.max_tokens_tables,
                retries=args.retries,
                sleep_seconds=args.sleep_seconds,
                disable_thinking=args.disable_thinking,
                chunk_lines=args.chunk_lines,
                overlap_lines=args.overlap_lines,
                use_llm=not args.no_llm_table_extraction,
                resume=not args.no_resume_passage_build,
            )
        elif dataset_type == "legal":
            build_loong_legal_passages(
                loong_path=loong_path,
                legal_json_path=args.legal_json_path,
                output_dir=work_dir,
                start_legal_query=args.start_query,
                limit_legal_queries=args.limit_queries,
                content_chars=args.content_chars,
            )
    else:
        print("\n[1/3] Skipping passage build.")
        if not os.path.exists(passages_path) or not os.path.exists(query_map_path):
            raise FileNotFoundError("passages.jsonl or query_passage_map.jsonl not found in work_dir")

    if not args.skip_record_build:
        print("\n[2/3] Building dataset-specific records in the unified schema...")
        if dataset_type == "paper":
            build_paper_records(passages_path=passages_path, output_dir=records_dir)
        elif dataset_type == "financial":
            build_financial_records(passages_path=passages_path, output_dir=records_dir)
        elif dataset_type == "legal":
            build_legal_records(passages_path=passages_path, output_dir=records_dir)
    else:
        print("\n[2/3] Skipping record build.")
        if not os.path.exists(records_path):
            raise FileNotFoundError(f"records.jsonl not found: {records_path}")

    if not args.skip_qa:
        print("\n[3/3] Running unified retrieval + generation + exact-match scoring...")
        metrics = run_eval(
            dataset_type=dataset_type,
            query_map_path=query_map_path,
            records_path=records_path,
            output_dir=results_dir,
            start=0,
            end=None,
            limit=args.limit_queries,
            base_url=args.base_url,
            api_key=args.api_key,
            llm_model=args.llm_model,
            temperature=args.temperature,
            max_tokens_plan=args.max_tokens_plan,
            max_tokens_answer=args.max_tokens_answer,
            retries=args.retries,
            sleep_seconds=args.sleep_seconds,
            disable_thinking=args.disable_thinking,
            embedding_model_path=args.embedding_model_path,
            embedding_batch_size=args.embedding_batch_size,
            no_embeddings=args.no_embeddings,
            disable_planner=args.disable_planner,
            top_k=args.top_k,
            skip_existing_results=args.skip_existing_results,
        )
        print(f"Unified EM: {metrics['exact_match_count']}/{metrics['num_finished']} = {metrics['exact_match_rate']:.4f}")
    else:
        print("\n[3/3] Skipping QA.")


if __name__ == "__main__":
    main()
