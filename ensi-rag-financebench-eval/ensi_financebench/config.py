from __future__ import annotations

import copy
import os
from pathlib import Path
from typing import Any

import yaml
from dotenv import load_dotenv


def load_config(path: str | Path) -> dict[str, Any]:
    load_dotenv()
    config_path = Path(path).expanduser().resolve()
    with config_path.open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle) or {}
    if not isinstance(config, dict):
        raise ValueError("The YAML config root must be a mapping.")
    config["_config_path"] = str(config_path)
    validate_config(config)
    return config


def validate_config(config: dict[str, Any]) -> None:
    dataset = config.get("dataset", {})
    start = int(dataset.get("start", 0))
    limit = int(dataset.get("limit", 5))
    if start < 0:
        raise ValueError("dataset.start must be >= 0")
    if limit < 1:
        raise ValueError("dataset.limit must be a positive integer")
    if config.get("execution", {}).get("query_order", "sequential") != "sequential":
        raise ValueError("FinanceBench QA must use execution.query_order=sequential")
    for stage in ("preprocessing", "qa", "justification", "judge"):
        if not config.get("models", {}).get(stage, {}).get("model"):
            raise ValueError(f"models.{stage}.model is required")


def with_overrides(
    config: dict[str, Any],
    *,
    start: int | None = None,
    limit: int | None = None,
    model: str | None = None,
    work_dir: str | None = None,
) -> dict[str, Any]:
    updated = copy.deepcopy(config)
    if start is not None:
        updated["dataset"]["start"] = start
    if limit is not None:
        updated["dataset"]["limit"] = limit
    if model:
        updated["models"]["preprocessing"]["model"] = model
        updated["models"]["qa"]["model"] = model
        updated["models"]["justification"]["model"] = model
    if work_dir:
        updated.setdefault("paths", {})["work_dir"] = work_dir
    validate_config(updated)
    return updated


def get_api_key(config: dict[str, Any]) -> str:
    api = config.get("openai", {})
    key = api.get("api_key") or os.getenv(str(api.get("api_key_env", "OPENAI_API_KEY")))
    if not key:
        raise RuntimeError(
            "OpenAI API key not found. Set OPENAI_API_KEY, put it in a private .env, "
            "or set openai.api_key in a private config."
        )
    return str(key)


def resolve_work_dir(config: dict[str, Any]) -> Path:
    configured = config.get("paths", {}).get("work_dir")
    if configured:
        return Path(configured).expanduser().resolve()
    dataset = config["dataset"]
    root = Path(config.get("paths", {}).get("output_root", "data/financebench_runs"))
    return (
        root
        / f"{dataset.get('split', 'train')}_q{int(dataset.get('start', 0))}_n{int(dataset.get('limit', 5))}"
    ).resolve()


def public_snapshot(config: dict[str, Any]) -> dict[str, Any]:
    value = copy.deepcopy(config)
    value.pop("_config_path", None)
    value.setdefault("openai", {})["api_key"] = None
    return value
