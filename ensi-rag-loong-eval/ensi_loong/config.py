from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any

import yaml
from dotenv import load_dotenv

ENV_PATTERN = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)(?::-([^}]*))?\}")


def _expand(value: Any) -> Any:
    if isinstance(value, dict):
        return {key: _expand(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_expand(item) for item in value]
    if not isinstance(value, str):
        return value

    def replace(match: re.Match[str]) -> str:
        name, default = match.group(1), match.group(2)
        if name in os.environ:
            return os.environ[name]
        if default is not None:
            return default
        return match.group(0)

    return os.path.expanduser(ENV_PATTERN.sub(replace, value))


def load_config(path: str | Path) -> dict[str, Any]:
    config_path = Path(path).expanduser().resolve()
    load_dotenv(config_path.parent.parent / ".env", override=False)
    with config_path.open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle) or {}
    if not isinstance(config, dict):
        raise ValueError("The configuration root must be a mapping.")
    config = _expand(config)
    config["_config_path"] = str(config_path)
    config["_project_root"] = str(config_path.parent.parent)
    return config


def resolve_path(config: dict[str, Any], value: str) -> Path:
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = Path(config["_project_root"]) / path
    return path.resolve()


def openai_api_key(config: dict[str, Any]) -> str:
    llm = config["openai"]
    explicit = str(llm.get("api_key", "") or "").strip()
    if explicit:
        return explicit
    env_name = str(llm.get("api_key_env", "OPENAI_API_KEY"))
    key = os.environ.get(env_name, "").strip()
    if not key:
        raise RuntimeError(
            f"OpenAI API key is missing. Set {env_name} or openai.api_key in the config."
        )
    return key
