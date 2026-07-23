from __future__ import annotations

from typing import Any, TypeVar

from openai import OpenAI
from pydantic import BaseModel

from ensi_oolong.config import get_api_settings

StructuredT = TypeVar("StructuredT", bound=BaseModel)


class OpenAIResponsesClient:
    """Small stage-aware wrapper around the OpenAI Responses API."""

    def __init__(self, config: dict[str, Any]) -> None:
        api = get_api_settings(config)
        kwargs: dict[str, Any] = {
            "api_key": api["api_key"],
            "base_url": api.get("base_url") or "https://api.openai.com/v1",
            "timeout": float(api.get("timeout_seconds", 180)),
            "max_retries": int(api.get("max_retries", 5)),
        }
        if api.get("organization"):
            kwargs["organization"] = api["organization"]
        if api.get("project"):
            kwargs["project"] = api["project"]
        self.client = OpenAI(**kwargs)
        self.models = config["models"]

    @staticmethod
    def _request_kwargs(stage: dict[str, Any]) -> dict[str, Any]:
        kwargs: dict[str, Any] = {
            "model": stage["model"],
            "max_output_tokens": int(stage.get("max_output_tokens", 1024)),
            "store": False,
        }
        if stage.get("temperature") is not None:
            kwargs["temperature"] = float(stage["temperature"])
        if stage.get("reasoning_effort"):
            kwargs["reasoning"] = {"effort": stage["reasoning_effort"]}
        return kwargs

    def text(
        self,
        stage_name: str,
        *,
        system: str,
        user: str,
        metadata: dict[str, str] | None = None,
    ) -> str:
        stage = self.models[stage_name]
        response = self.client.responses.create(
            input=[
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            metadata=metadata or {},
            **self._request_kwargs(stage),
        )
        return (response.output_text or "").strip()

    def structured(
        self,
        stage_name: str,
        schema: type[StructuredT],
        *,
        system: str,
        user: str,
        metadata: dict[str, str] | None = None,
    ) -> StructuredT:
        stage = self.models[stage_name]
        response = self.client.responses.parse(
            input=[
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            text_format=schema,
            metadata=metadata or {},
            **self._request_kwargs(stage),
        )
        if response.output_parsed is None:
            raise RuntimeError(
                f"Model {stage['model']} returned no parsed structured output for stage {stage_name}."
            )
        return response.output_parsed
