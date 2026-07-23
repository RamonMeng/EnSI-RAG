from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from ensi_oolong.config import load_config, public_config_snapshot, resolve_work_dir, with_overrides
from ensi_oolong.steps import STEP_FUNCTIONS, run_querywise_qa, step4_score

DEFAULT_CONFIG = "configs/oolong_openai.yaml"


def add_common_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--config", default=DEFAULT_CONFIG, help="Path to the YAML config.")
    parser.add_argument(
        "--start",
        type=int,
        default=None,
        help="Zero-based query offset after dataset/context/task filters.",
    )
    parser.add_argument("--limit", type=int, default=None, help="Number of filtered queries; -1 means all.")
    parser.add_argument(
        "--model",
        default=None,
        help="Convenience override: use one model for extraction, answering, and evaluation.",
    )
    parser.add_argument("--work-dir", default=None, help="Override the run directory.")


def config_from_args(args: argparse.Namespace) -> dict[str, Any]:
    return with_overrides(
        load_config(args.config),
        start=args.start,
        limit=args.limit,
        model=args.model,
        work_dir=args.work_dir,
    )


def run_single_step(step: int, description: str) -> None:
    parser = argparse.ArgumentParser(description=description)
    add_common_arguments(parser)
    args = parser.parse_args()
    config = config_from_args(args)
    print(f"Work directory: {resolve_work_dir(config)}")
    STEP_FUNCTIONS[step](config)


def pipeline_main() -> None:
    parser = argparse.ArgumentParser(
        description="Run strict query-wise OOLONG QA, then evaluate all completed predictions."
    )
    add_common_arguments(parser)
    parser.add_argument(
        "--no-resume",
        action="store_true",
        help="Recompute QA and evaluation even when per-query artifacts already exist.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate and print the resolved configuration without downloads or API calls.",
    )
    args = parser.parse_args()
    config = config_from_args(args)
    if args.no_resume:
        config.setdefault("execution", {})["resume"] = False

    work_dir = resolve_work_dir(config)
    print(f"Work directory: {work_dir}")
    print(
        "Query slice: "
        f"start={config['dataset']['start']}, limit={config['dataset']['limit']} "
        "(applied after filters)"
    )
    if args.dry_run:
        print(json.dumps(public_config_snapshot(config), ensure_ascii=False, indent=2))
        return

    work_dir.mkdir(parents=True, exist_ok=True)
    print("\n===== QA PHASE: STRICT QUERY-WISE EXECUTION =====")
    run_querywise_qa(config)
    print("\n===== EVALUATION PHASE: SCORE ALL PREDICTIONS =====")
    step4_score(config)
    metrics_path = work_dir / "metrics.json"
    if metrics_path.exists():
        print(f"\nComplete. Final metrics: {metrics_path}")


def qa_main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Run OOLONG QA sequentially: fully process and answer one query before "
            "moving to the next. This command does not score predictions."
        )
    )
    add_common_arguments(parser)
    parser.add_argument(
        "--no-resume",
        action="store_true",
        help="Recompute query artifacts even when a strict query-wise prediction exists.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate and print the resolved configuration without downloads or API calls.",
    )
    args = parser.parse_args()
    config = config_from_args(args)
    if args.no_resume:
        config.setdefault("execution", {})["resume"] = False

    work_dir = resolve_work_dir(config)
    print(f"Work directory: {work_dir}")
    print(
        "Query slice: "
        f"start={config['dataset']['start']}, limit={config['dataset']['limit']} "
        "(applied after filters)"
    )
    if args.dry_run:
        print(json.dumps(public_config_snapshot(config), ensure_ascii=False, indent=2))
        return
    run_querywise_qa(config)


def score_existing_main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate all completed OOLONG predictions with the Sliders protocol. "
            "This command never runs QA."
        )
    )
    add_common_arguments(parser)
    parser.add_argument(
        "--no-resume",
        action="store_true",
        help="Recompute all score artifacts instead of reusing compatible cached scores.",
    )
    args = parser.parse_args()
    config = config_from_args(args)
    if args.no_resume:
        config.setdefault("execution", {})["resume"] = False
    print(f"Work directory: {resolve_work_dir(config)}")
    step4_score(config)


def ensure_repo_root() -> None:
    if not Path(DEFAULT_CONFIG).exists():
        raise SystemExit("Run this command from the repository root, or pass an explicit --config path.")
