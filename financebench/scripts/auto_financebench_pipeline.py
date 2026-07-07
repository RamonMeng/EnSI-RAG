#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
One-command FinanceBench EnSI-RAG pipeline.

This assumes you already ran:
  scripts/00_download_convert_financebench_pdfs_to_md.py

Then this script runs:
  01 passage build
  02 record build + embeddings
  03 QA
  optional 04 eval
"""

import argparse
import os
import shlex
import subprocess
import sys
from pathlib import Path


def run(cmd, cwd=None):
    print("\n" + "=" * 100)
    print("RUN:", " ".join(shlex.quote(str(x)) for x in cmd))
    print("=" * 100)
    subprocess.run(cmd, cwd=cwd, check=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", type=str, default="data")
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--limit", type=int, default=150)
    ap.add_argument("--skip_passage_build", action="store_true")
    ap.add_argument("--skip_record_build", action="store_true")
    ap.add_argument("--skip_qa", action="store_true")
    ap.add_argument("--run_eval", action="store_true")

    ap.add_argument("--base_url", type=str, default="http://localhost:8000/v1")
    ap.add_argument("--api_key", type=str, default=os.environ.get("OPENAI_API_KEY", "EMPTY"))
    ap.add_argument("--llm_model", type=str, default="qwen3-32B")
    ap.add_argument("--judge_model", type=str, default=None)
    ap.add_argument("--disable_thinking", action="store_true")

    ap.add_argument("--embedding_model_path", type=str, default="../../litsearch/qwen3-embedding-8B")
    ap.add_argument("--embedding_batch_size", type=int, default=16)
    ap.add_argument("--embedding_device", type=str, default=None)

    ap.add_argument("--no_llm_records", action="store_true")
    ap.add_argument("--skip_existing_qa", action="store_true")
    args = ap.parse_args()

    scripts_dir = Path(__file__).resolve().parent

    common_llm = [
        "--base_url", args.base_url,
        "--api_key", args.api_key,
        "--llm_model", args.llm_model,
    ]
    if args.disable_thinking:
        common_llm.append("--disable_thinking")

    common_emb = [
        "--embedding_model_path", args.embedding_model_path,
        "--embedding_batch_size", str(args.embedding_batch_size),
    ]
    if args.embedding_device:
        common_emb += ["--embedding_device", args.embedding_device]

    if not args.skip_passage_build:
        run([
            sys.executable, str(scripts_dir / "01_build_financebench_passages.py"),
            "--data_dir", args.data_dir,
            "--overwrite",
        ])

    if not args.skip_record_build:
        cmd = [
            sys.executable, str(scripts_dir / "02_build_financebench_records.py"),
            "--data_dir", args.data_dir,
            "--start", "0",
        ] + common_llm + common_emb
        if args.no_llm_records:
            cmd.append("--no_llm")
        run(cmd)

    if not args.skip_qa:
        cmd = [
            sys.executable, str(scripts_dir / "03_run_financebench_qa.py"),
            "--data_dir", args.data_dir,
            "--start", str(args.start),
            "--limit", str(args.limit),
        ] + common_llm + common_emb
        if args.skip_existing_qa:
            cmd.append("--skip_existing")
        run(cmd)

    if args.run_eval:
        judge_model = args.judge_model or args.llm_model
        cmd = [
            sys.executable, str(scripts_dir / "04_eval_financebench.py"),
            "--predictions_path", str(Path(args.data_dir) / "results" / "predictions.jsonl"),
            "--out_dir", str(Path(args.data_dir) / "results"),
            "--base_url", args.base_url,
            "--api_key", args.api_key,
            "--judge_model", judge_model,
        ]
        if args.disable_thinking:
            cmd.append("--disable_thinking")
        run(cmd)


if __name__ == "__main__":
    main()
