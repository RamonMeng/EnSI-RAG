from __future__ import annotations

import argparse

from .config import load_config, resolve_path
from .io_utils import read_jsonl
from .pipeline import rebuild_official_predictions, run_qa
from .selection import normalize_requested_domain, run_selection


def _add_experiment_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--domain",
        type=normalize_requested_domain,
        required=True,
        help="paper, legal, financial_en, or financial_zh",
    )
    parser.add_argument(
        "--num-queries",
        type=int,
        required=True,
        help="Number selected from this domain; use a multiple of 10.",
    )


def _load_experiment_config(
    config_path: str,
    domain: str,
    num_queries: int,
) -> dict:
    config = load_config(config_path)
    base_run_root = resolve_path(config, config["output"]["base_run_root"])
    config["output"]["run_root"] = str(
        base_run_root / domain / f"n{num_queries}"
    )
    return config


def select_main() -> None:
    parser = argparse.ArgumentParser(description="Select a deterministic, level-balanced Loong evaluation manifest.")
    parser.add_argument("--config", default="configs/loong_openai.yaml")
    _add_experiment_arguments(parser)
    args = parser.parse_args()
    manifest, report = run_selection(
        _load_experiment_config(args.config, args.domain, args.num_queries),
        requested_domain=args.domain,
        num_queries=args.num_queries,
    )
    print(f"Manifest: {manifest}")
    print(f"Selection report: {report}")


def qa_main() -> None:
    parser = argparse.ArgumentParser(description="Run strict query-isolated Loong preprocessing and QA.")
    parser.add_argument("--config", default="configs/loong_openai.yaml")
    _add_experiment_arguments(parser)
    parser.add_argument("--start-query", type=int, default=0)
    parser.add_argument(
        "--run-count",
        type=int,
        help="Optional number of manifest queries to process in this invocation.",
    )
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--continue-on-error", action="store_true")
    args = parser.parse_args()
    summary = run_qa(
        _load_experiment_config(args.config, args.domain, args.num_queries),
        start_query=args.start_query,
        num_queries=args.run_count,
        force=args.force,
        continue_on_error=True if args.continue_on_error else None,
    )
    print(summary)


def export_main() -> None:
    parser = argparse.ArgumentParser(description="Validate and export predictions for the official Loong evaluator.")
    parser.add_argument("--config", default="configs/loong_openai.yaml")
    _add_experiment_arguments(parser)
    parser.add_argument("--allow-partial", action="store_true")
    args = parser.parse_args()
    config = _load_experiment_config(args.config, args.domain, args.num_queries)
    run_root = resolve_path(config, config["output"]["run_root"])
    output, summary = rebuild_official_predictions(
        run_root / "selected_queries.jsonl",
        run_root,
        require_complete=not args.allow_partial,
    )
    print(f"Official evaluator input: {output}")
    print(summary)


def pipeline_main() -> None:
    parser = argparse.ArgumentParser(description="Select queries, then run strict sequential Loong QA. Scoring remains official/external.")
    parser.add_argument("--config", default="configs/loong_openai.yaml")
    _add_experiment_arguments(parser)
    parser.add_argument("--start-query", type=int, default=0)
    parser.add_argument("--run-count", type=int)
    parser.add_argument("--force-selection", action="store_true")
    parser.add_argument("--force-queries", action="store_true")
    args = parser.parse_args()
    config = _load_experiment_config(args.config, args.domain, args.num_queries)
    run_root = resolve_path(config, config["output"]["run_root"])
    if args.force_selection or not (run_root / "selected_queries.jsonl").exists():
        run_selection(
            config,
            requested_domain=args.domain,
            num_queries=args.num_queries,
        )
    else:
        existing_total = len(read_jsonl(run_root / "selected_queries.jsonl"))
        if existing_total != args.num_queries:
            raise ValueError(
                f"Existing manifest contains {existing_total} queries, but "
                f"--num-queries={args.num_queries}. Use --force-selection or "
                "choose a new output.run_root."
            )
    summary = run_qa(
        config,
        start_query=args.start_query,
        num_queries=args.run_count,
        force=args.force_queries,
    )
    print(summary)
