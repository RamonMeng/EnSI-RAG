from __future__ import annotations

import copy
import os
import re
from pathlib import Path
from typing import Any

import yaml
from dotenv import load_dotenv

ENV_PATTERN = re.compile(r"^\$\{([A-Za-z_][A-Za-z0-9_]*)\}$")


def _expand_env(value: Any) -> Any:
    if isinstance(value, dict):
        return {key: _expand_env(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_expand_env(item) for item in value]
    if isinstance(value, str):
        match = ENV_PATTERN.match(value)
        if match:
            return os.getenv(match.group(1), "")
    return value


def load_config(path: str | Path) -> dict[str, Any]:
    load_dotenv()
    config_path = Path(path).expanduser().resolve()
    with config_path.open("r", encoding="utf-8") as handle:
        raw = yaml.safe_load(handle) or {}
    if not isinstance(raw, dict):
        raise ValueError(f"Config root must be a mapping: {config_path}")
    config = _expand_env(raw)
    config["_config_path"] = str(config_path)
    validate_config(config)
    return config


def validate_config(config: dict[str, Any]) -> None:
    dataset = config.get("dataset", {})
    start = int(dataset.get("start", 0))
    limit = int(dataset.get("limit", 20))
    if start < 0:
        raise ValueError("dataset.start must be >= 0")
    if limit == 0 or limit < -1:
        raise ValueError("dataset.limit must be -1 or a positive integer")

    execution = config.get("execution", {})
    for key in ("record_batch_size", "record_workers", "evaluation_workers"):
        if int(execution.get(key, 1)) < 1:
            raise ValueError(f"execution.{key} must be >= 1")
    if str(execution.get("query_order", "sequential")) != "sequential":
        raise ValueError(
            "execution.query_order must be sequential: each query must finish QA "
            "before the next query starts."
        )

    embedding = config.get("embedding", {})
    strategy = str(embedding.get("retrieval_strategy", "all_records"))
    if strategy != "all_records":
        raise ValueError(
            "OOLONG main-result evaluation requires embedding.retrieval_strategy=all_records "
            "because aggregation questions depend on every instance."
        )

    for stage in ("record_extractor", "answer", "judge", "numeric_extractor"):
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
        for stage in ("record_extractor", "answer", "judge", "numeric_extractor"):
            updated["models"][stage]["model"] = model
    if work_dir:
        updated.setdefault("paths", {})["work_dir"] = work_dir
    validate_config(updated)
    return updated


def resolve_work_dir(config: dict[str, Any]) -> Path:
    configured = config.get("paths", {}).get("work_dir")
    if configured:
        return Path(configured).expanduser().resolve()

    dataset = config["dataset"]
    root = Path(config.get("paths", {}).get("output_root", "data/oolong_runs"))
    context_len = dataset.get("context_len")
    context_tag = f"{int(context_len) // 1024}k" if context_len else "all_contexts"
    limit = int(dataset.get("limit", 20))
    limit_tag = "all" if limit < 0 else str(limit)
    name = f"{dataset.get('split', 'test')}_{context_tag}_q{int(dataset.get('start', 0))}_n{limit_tag}"
    return (root / name).resolve()


def get_api_settings(config: dict[str, Any]) -> dict[str, Any]:
    settings = dict(config.get("openai", {}))
    key = settings.get("api_key")
    if not key:
        key = os.getenv(str(settings.get("api_key_env", "OPENAI_API_KEY")))
    if not key:
        raise RuntimeError(
            "OpenAI API key not found. Set OPENAI_API_KEY, use a .env file, "
            "or set openai.api_key in your private config."
        )
    settings["api_key"] = key
    if os.getenv("OPENAI_BASE_URL"):
        settings["base_url"] = os.environ["OPENAI_BASE_URL"]
    return settings


def public_config_snapshot(config: dict[str, Any]) -> dict[str, Any]:
    snapshot = copy.deepcopy(config)
    snapshot.pop("_config_path", None)
    if "openai" in snapshot:
        snapshot["openai"]["api_key"] = None
    return snapshot
