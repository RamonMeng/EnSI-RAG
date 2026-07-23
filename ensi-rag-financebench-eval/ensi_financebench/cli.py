from __future__ import annotations

import argparse
import json
import subprocess
import sys

from ensi_financebench.config import load_config, with_overrides
from ensi_financebench.runner import run_pipeline
from ensi_financebench.scoring import evaluate


def _common(description: str) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--config", default="configs/financebench_openai.yaml")
    parser.add_argument("--start", type=int)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--model")
    parser.add_argument("--work-dir")
    return parser


def _load(args: argparse.Namespace):
    return with_overrides(
        load_config(args.config), start=args.start, limit=args.limit, model=args.model, work_dir=args.work_dir
    )


def prepare_main() -> None:
    args = _common("Download selected FinanceBench filings and convert them to Markdown.").parse_args()
    config = _load(args)
    dataset, paths = config["dataset"], config.get("paths", {})
    cmd = [
        sys.executable, "-m", "ensi_financebench.document_preparation",
        "--out_dir", str(paths.get("data_dir", "data/financebench")),
        "--split", str(dataset.get("split", "train")),
        "--start", str(dataset["start"]),
        "--limit", str(dataset["limit"]),
    ]
    subprocess.run(cmd, check=True)


def index_main() -> None:
    args = _common("Build the query-isolated FinanceBench document cache.").parse_args()
    run_pipeline(_load(args), qa=False)


def qa_main() -> None:
    args = _common("Run sequential FinanceBench QA without evaluation.").parse_args()
    run_pipeline(_load(args), qa=True)


def score_main() -> None:
    args = _common("Evaluate saved FinanceBench predictions with the exact Sliders prompts.").parse_args()
    print(json.dumps(evaluate(_load(args)), ensure_ascii=False, indent=2))


def auto_qa_main() -> None:
    args = _common("Run FinanceBench Steps 00-02; scoring remains a separate command.").parse_args()
    config = _load(args)
    dataset, paths = config["dataset"], config.get("paths", {})
    cmd = [
        sys.executable, "-m", "ensi_financebench.document_preparation",
        "--out_dir", str(paths.get("data_dir", "data/financebench")),
        "--split", str(dataset.get("split", "train")),
        "--start", str(dataset["start"]),
        "--limit", str(dataset["limit"]),
    ]
    subprocess.run(cmd, check=True)
    run_pipeline(config, qa=False)
    run_pipeline(config, qa=True)
