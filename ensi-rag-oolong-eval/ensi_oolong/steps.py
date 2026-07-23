from __future__ import annotations

import hashlib
import json
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field
from tqdm import tqdm

from ensi_oolong.common import (
    chunks,
    extract_labels,
    load_jsonl,
    normalize_space,
    parse_date,
    parse_instances,
    read_json,
    write_json,
    write_jsonl,
)
from ensi_oolong.config import public_config_snapshot, resolve_work_dir
from ensi_oolong.openai_client import OpenAIResponsesClient
from ensi_oolong.scoring import compute_metrics, evaluate_prediction, metrics_markdown

RECORD_SYSTEM = """You are an exact text classification engine.
Classify every supplied instance according to the task definition.
Use only labels from ALLOWED_LABELS. Never omit an item."""

ANSWER_SYSTEM = """You are the final reasoning and answer-generation component
of an Entity-Structure Indexed RAG system.

Answer the original question using only the retrieved EnSI metadata supplied by the user.
The metadata was computed from LLM-extracted index entries of the form
[entity][oolong_instance][label: value], with user and date metadata.

Rules:
1. Do not use outside knowledge.
2. Perform comparisons, ranking, arithmetic, and the final decision from the metadata.
3. Output no explanation, reasoning, markdown, or code fence.
4. Return exactly one answer line in the requested format.
5. Never invent a label, user, date, or number absent from the metadata."""


class ClassificationItem(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str
    label: str
    confidence: float | None = Field(default=None, ge=0.0, le=1.0)


class ClassificationBatch(BaseModel):
    model_config = ConfigDict(extra="forbid")

    items: list[ClassificationItem]


def _matches_filters(row: dict[str, Any], dataset: dict[str, Any]) -> bool:
    if (
        dataset.get("dataset_filter")
        and normalize_space(row.get("dataset")).casefold()
        != normalize_space(dataset["dataset_filter"]).casefold()
    ):
        return False
    if (
        dataset.get("task_group")
        and normalize_space(row.get("task_group")).casefold()
        != normalize_space(dataset["task_group"]).casefold()
    ):
        return False
    if dataset.get("context_len") is not None:
        try:
            if int(row.get("context_len", 0)) != int(dataset["context_len"]):
                return False
        except (TypeError, ValueError):
            return False
    return True


def _iter_source_rows(dataset: dict[str, Any]):
    if dataset.get("local_jsonl"):
        yield from load_jsonl(dataset["local_jsonl"])
        return

    from datasets import load_dataset

    stream = load_dataset(
        dataset.get("name", "oolongbench/oolong-synth"),
        split=dataset.get("split", "test"),
        streaming=True,
        cache_dir=dataset.get("cache_dir"),
    )
    yield from stream


def step0_download(config: dict[str, Any]) -> Path:
    work_dir = resolve_work_dir(config)
    work_dir.mkdir(parents=True, exist_ok=True)
    dataset = config["dataset"]
    start = int(dataset.get("start", 0))
    limit = int(dataset.get("limit", 20))
    selected: list[dict[str, Any]] = []
    filtered_index = -1

    for source_split_index, source_row in enumerate(_iter_source_rows(dataset)):
        row = dict(source_row)
        if not _matches_filters(row, dataset):
            continue
        filtered_index += 1
        if filtered_index < start:
            continue
        if limit >= 0 and len(selected) >= limit:
            break
        row["selected_query_index"] = filtered_index
        row["run_query_index"] = len(selected)
        row["source_split_index"] = source_split_index
        row["source_split"] = dataset.get("split", "test")
        selected.append(row)

    if not selected:
        raise RuntimeError(
            "No OOLONG rows matched the configured split, filters, context length, start, and limit."
        )
    if limit >= 0 and len(selected) < limit:
        print(f"Warning: requested {limit} rows but only {len(selected)} matched.")

    output = work_dir / "selected_queries.jsonl"
    write_jsonl(output, selected)
    write_json(
        work_dir / "selection_manifest.json",
        {
            "dataset": dataset.get("name"),
            "split": dataset.get("split"),
            "context_len": dataset.get("context_len"),
            "start_after_filters": start,
            "requested_limit": limit,
            "selected_count": len(selected),
            "first_selected_query_index": selected[0]["selected_query_index"],
            "last_selected_query_index": selected[-1]["selected_query_index"],
            "config": public_config_snapshot(config),
        },
    )
    print(f"Step 0: wrote {len(selected)} selected queries to {output}")
    return output


def step1_build_passages(config: dict[str, Any]) -> Path:
    work_dir = resolve_work_dir(config)
    rows = load_jsonl(work_dir / "selected_queries.jsonl")
    by_context: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_context[str(row.get("context_window_id"))].append(row)

    passages: list[dict[str, Any]] = []
    query_map: list[dict[str, Any]] = []
    contexts: list[dict[str, Any]] = []
    for context_id, query_rows in tqdm(by_context.items(), desc="Building OOLONG passages"):
        exemplar = query_rows[0]
        context = str(exemplar.get("context_window_text", ""))
        prefix, instances = parse_instances(context)
        labels = extract_labels([prefix] + [str(row.get("question", "")) for row in query_rows])
        if not labels:
            raise RuntimeError(f"No candidate labels inferred for context_window_id={context_id}")

        contexts.append(
            {
                "context_window_id": context_id,
                "dataset": exemplar.get("dataset"),
                "context_len": exemplar.get("context_len"),
                "instruction_prefix": prefix,
                "candidate_labels": labels,
                "num_labels": exemplar.get("num_labels"),
                "num_instances": len(instances),
            }
        )
        passage_ids: list[str] = []
        for instance in instances:
            raw_key = f"{context_id}|{instance['local_instance_index']}|{instance.get('text', '')}"
            passage_id = "oolong_" + hashlib.sha1(raw_key.encode("utf-8")).hexdigest()[:16]
            passage_ids.append(passage_id)
            passages.append(
                {
                    "passage_id": passage_id,
                    "context_window_id": context_id,
                    "dataset": exemplar.get("dataset"),
                    "entity": f"context={context_id};instance={instance['local_instance_index']}",
                    "entity_type": "oolong_instance",
                    "passage_type": "oolong_atomic_instance",
                    "date_raw": instance.get("date_raw", ""),
                    "date_iso": instance.get("date_iso", ""),
                    "user_id": instance.get("user_id", ""),
                    "text": instance.get("text", ""),
                    "raw": instance.get("raw", ""),
                    "local_instance_index": instance["local_instance_index"],
                    "candidate_labels": labels,
                    "instruction_prefix": prefix,
                }
            )
        for row in query_rows:
            query_map.append(
                {
                    "selected_query_index": row.get("selected_query_index"),
                    "run_query_index": row.get("run_query_index"),
                    "source_split_index": row.get("source_split_index"),
                    "id": row.get("id"),
                    "context_window_id": context_id,
                    "passage_ids": passage_ids,
                    "row": row,
                }
            )

    write_jsonl(work_dir / "passages.jsonl", passages)
    write_jsonl(work_dir / "contexts.jsonl", contexts)
    write_jsonl(
        work_dir / "query_passage_map.jsonl",
        sorted(query_map, key=lambda item: int(item.get("run_query_index", 0))),
    )
    print(f"Step 1: {len(passages)} passages, {len(contexts)} contexts, {len(query_map)} query mappings")
    return work_dir / "passages.jsonl"


def _classify_batch(
    client: OpenAIResponsesClient,
    context_id: str,
    batch: list[dict[str, Any]],
    labels: list[str],
    definition: str,
    attempts: int,
) -> list[ClassificationItem]:
    pending = {str(row["passage_id"]): row for row in batch}
    completed: dict[str, ClassificationItem] = {}
    allowed = {normalize_space(label).casefold(): str(label) for label in labels}

    for attempt in range(attempts + 1):
        if not pending:
            break
        payload = [{"id": key, "instance": row.get("text", "")} for key, row in pending.items()]
        prompt = (
            f"TASK_DEFINITION:\n{definition}\n\n"
            f"ALLOWED_LABELS:\n{json.dumps(labels, ensure_ascii=False)}\n\n"
            f"INSTANCES:\n{json.dumps(payload, ensure_ascii=False)}\n\n"
            "Return one item for every supplied id. Each label must be copied exactly "
            "from ALLOWED_LABELS."
        )
        result = client.structured(
            "record_extractor",
            ClassificationBatch,
            system=RECORD_SYSTEM,
            user=prompt,
            metadata={
                "stage": "oolong_record_extraction",
                "context_id": context_id,
                "attempt": str(attempt),
            },
        )
        for item in result.items:
            item_id = str(item.id)
            normalized = normalize_space(item.label).casefold()
            if item_id in pending and normalized in allowed:
                item.label = allowed[normalized]
                completed[item_id] = item
                pending.pop(item_id, None)

    if pending:
        missing = ", ".join(sorted(pending))
        raise RuntimeError(
            f"Extractor omitted or returned invalid labels for {len(pending)} passages "
            f"in context {context_id}: {missing}"
        )
    return [completed[str(row["passage_id"])] for row in batch]


def step2_build_records(config: dict[str, Any]) -> Path:
    work_dir = resolve_work_dir(config)
    passages = load_jsonl(work_dir / "passages.jsonl")
    records_path = work_dir / "records" / "oolong_records.jsonl"
    resume = bool(config.get("execution", {}).get("resume", True))
    existing: dict[str, dict[str, Any]] = {}
    if resume and records_path.exists():
        existing = {str(row.get("passage_id")): row for row in load_jsonl(records_path)}

    by_context: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for passage in passages:
        by_context[str(passage.get("context_window_id"))].append(passage)

    batch_size = int(config.get("execution", {}).get("record_batch_size", 24))
    attempts = int(config.get("execution", {}).get("application_retries", 2))
    tasks: list[tuple[str, list[dict[str, Any]], list[str], str]] = []
    for context_id, context_passages in by_context.items():
        context_passages.sort(key=lambda row: int(row.get("local_instance_index", 0)))
        pending = [row for row in context_passages if str(row["passage_id"]) not in existing]
        labels = [
            str(item)
            for item in (context_passages[0].get("candidate_labels", []) if context_passages else [])
        ]
        definition = str(context_passages[0].get("instruction_prefix", "") if context_passages else "")
        for batch in chunks(pending, batch_size):
            tasks.append((context_id, list(batch), labels, definition))

    client = OpenAIResponsesClient(config) if tasks else None
    extracted: dict[str, ClassificationItem] = {}
    workers = int(config.get("execution", {}).get("record_workers", 4))
    if tasks:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = {
                pool.submit(_classify_batch, client, context_id, batch, labels, definition, attempts): batch
                for context_id, batch, labels, definition in tasks
            }
            for future in tqdm(as_completed(futures), total=len(futures), desc="Extracting EnSI records"):
                batch = futures[future]
                for passage, item in zip(batch, future.result(), strict=True):
                    extracted[str(passage["passage_id"])] = item

    all_records: list[dict[str, Any]] = []
    for passage in passages:
        passage_id = str(passage["passage_id"])
        if passage_id in existing:
            all_records.append(existing[passage_id])
            continue
        item = extracted[passage_id]
        label = normalize_space(item.label)
        all_records.append(
            {
                "record_id": "rec_" + passage_id,
                "passage_id": passage_id,
                "context_window_id": str(passage.get("context_window_id")),
                "dataset": passage.get("dataset"),
                "entity": passage.get("entity"),
                "entity_type": "oolong_instance",
                "association_kind": "property",
                "association_name": "label",
                "association_value": label,
                "label": label,
                "user_id": passage.get("user_id", ""),
                "date_raw": passage.get("date_raw", ""),
                "date_iso": passage.get("date_iso", ""),
                "text": passage.get("text", ""),
                "candidate_labels": passage.get("candidate_labels", []),
                "confidence": item.confidence,
                "index_key": f"[{passage.get('entity')}][oolong_instance][label: {label}]",
            }
        )

    all_records.sort(
        key=lambda row: (
            str(row.get("context_window_id")),
            str(row.get("passage_id")),
        )
    )
    if config.get("execution", {}).get("fail_on_empty_label", True):
        empty = [row for row in all_records if not normalize_space(row.get("label"))]
        if empty:
            raise RuntimeError(f"{len(empty)} extracted records have empty labels.")
    write_jsonl(records_path, all_records)
    print(f"Step 2: wrote {len(all_records)} EnSI records to {records_path}")
    return records_path


def _build_passages_for_query(row: dict[str, Any]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    context_id = str(row.get("context_window_id"))
    query_index = int(row.get("selected_query_index", row.get("run_query_index", 0)))
    context = str(row.get("context_window_text", ""))
    prefix, instances = parse_instances(context)
    labels = extract_labels([prefix, str(row.get("question", ""))])
    if not labels:
        raise RuntimeError(
            f"No candidate labels inferred for selected_query_index={query_index}, "
            f"context_window_id={context_id}"
        )

    passages: list[dict[str, Any]] = []
    for instance in instances:
        raw_key = (
            f"{query_index}|{context_id}|{instance['local_instance_index']}|"
            f"{instance.get('text', '')}"
        )
        passage_id = "oolong_" + hashlib.sha1(raw_key.encode("utf-8")).hexdigest()[:16]
        passages.append(
            {
                "passage_id": passage_id,
                "selected_query_index": query_index,
                "context_window_id": context_id,
                "dataset": row.get("dataset"),
                "entity": (
                    f"query={query_index};context={context_id};"
                    f"instance={instance['local_instance_index']}"
                ),
                "entity_type": "oolong_instance",
                "passage_type": "oolong_atomic_instance",
                "date_raw": instance.get("date_raw", ""),
                "date_iso": instance.get("date_iso", ""),
                "user_id": instance.get("user_id", ""),
                "text": instance.get("text", ""),
                "raw": instance.get("raw", ""),
                "local_instance_index": instance["local_instance_index"],
                "candidate_labels": labels,
                "instruction_prefix": prefix,
            }
        )

    context_meta = {
        "selected_query_index": query_index,
        "context_window_id": context_id,
        "dataset": row.get("dataset"),
        "context_len": row.get("context_len"),
        "instruction_prefix": prefix,
        "candidate_labels": labels,
        "num_labels": row.get("num_labels"),
        "num_instances": len(instances),
    }
    return passages, context_meta


def _build_records_for_query(
    config: dict[str, Any],
    client: OpenAIResponsesClient,
    passages: list[dict[str, Any]],
    context_meta: dict[str, Any],
    records_path: Path,
) -> list[dict[str, Any]]:
    resume = bool(config.get("execution", {}).get("resume", True))
    records_signature = {
        "record_extractor_model": config["models"]["record_extractor"]["model"],
        "selected_query_index": context_meta.get("selected_query_index"),
        "context_window_id": context_meta.get("context_window_id"),
        "candidate_labels": context_meta.get("candidate_labels", []),
        "passage_ids": [row.get("passage_id") for row in passages],
    }
    manifest_path = records_path.with_name("records_manifest.json")
    existing: dict[str, dict[str, Any]] = {}
    if resume and records_path.exists() and manifest_path.exists():
        manifest = read_json(manifest_path)
        if manifest.get("records_signature") == records_signature:
            existing = {str(row.get("passage_id")): row for row in load_jsonl(records_path)}

    pending = [row for row in passages if str(row["passage_id"]) not in existing]
    labels = [str(item) for item in context_meta.get("candidate_labels", [])]
    definition = str(context_meta.get("instruction_prefix", ""))
    context_id = str(context_meta.get("context_window_id"))
    batch_size = int(config.get("execution", {}).get("record_batch_size", 24))
    attempts = int(config.get("execution", {}).get("application_retries", 2))
    tasks = [list(batch) for batch in chunks(pending, batch_size)]
    extracted: dict[str, ClassificationItem] = {}

    workers = int(config.get("execution", {}).get("record_workers", 4))
    if tasks:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = {
                pool.submit(
                    _classify_batch,
                    client,
                    context_id,
                    batch,
                    labels,
                    definition,
                    attempts,
                ): batch
                for batch in tasks
            }
            for future in as_completed(futures):
                batch = futures[future]
                for passage, item in zip(batch, future.result(), strict=True):
                    extracted[str(passage["passage_id"])] = item

    records: list[dict[str, Any]] = []
    for passage in passages:
        passage_id = str(passage["passage_id"])
        if passage_id in existing:
            records.append(existing[passage_id])
            continue
        item = extracted[passage_id]
        label = normalize_space(item.label)
        records.append(
            {
                "record_id": "rec_" + passage_id,
                "passage_id": passage_id,
                "selected_query_index": context_meta.get("selected_query_index"),
                "context_window_id": context_id,
                "dataset": passage.get("dataset"),
                "entity": passage.get("entity"),
                "entity_type": "oolong_instance",
                "association_kind": "property",
                "association_name": "label",
                "association_value": label,
                "label": label,
                "user_id": passage.get("user_id", ""),
                "date_raw": passage.get("date_raw", ""),
                "date_iso": passage.get("date_iso", ""),
                "text": passage.get("text", ""),
                "candidate_labels": passage.get("candidate_labels", []),
                "confidence": item.confidence,
                "index_key": f"[{passage.get('entity')}][oolong_instance][label: {label}]",
            }
        )

    if config.get("execution", {}).get("fail_on_empty_label", True):
        empty = [row for row in records if not normalize_space(row.get("label"))]
        if empty:
            raise RuntimeError(f"{len(empty)} extracted records have empty labels.")
    write_jsonl(records_path, records)
    write_json(manifest_path, {"records_signature": records_signature, "record_count": len(records)})
    return records


def _sorted_counter(counter: Counter[str]) -> dict[str, int]:
    return {str(key): int(value) for key, value in sorted(counter.items(), key=lambda item: str(item[0]))}


def _nested_counter(rows) -> dict[str, dict[str, int]]:
    table: dict[str, Counter[str]] = defaultdict(Counter)
    for outer, inner in rows:
        if outer and inner:
            table[str(outer)][str(inner)] += 1
    return {
        outer: _sorted_counter(counter)
        for outer, counter in sorted(table.items(), key=lambda item: str(item[0]))
    }


def _month_key(date_iso: str) -> str:
    try:
        parsed = date.fromisoformat(date_iso)
        return f"{parsed.year:04d}-{parsed.month:02d}"
    except Exception:
        return ""


def _quoted_labels(question: str) -> list[str]:
    values: list[str] = []
    for pattern in (r"label\s+['\"]([^'\"]+)['\"]", r"labels?\s+['\"]([^'\"]+)['\"]"):
        for match in __import__("re").finditer(pattern, question or "", flags=__import__("re").I):
            value = normalize_space(match.group(1))
            if value and value not in values:
                values.append(value)
    return values


def _mentioned_users(question: str) -> list[str]:
    import re

    values: list[str] = []
    for pattern in (r"User\s*:?\s*(\d+)", r"user ID\s*:?\s*(\d+)"):
        for match in re.finditer(pattern, question or "", flags=re.I):
            if match.group(1) not in values:
                values.append(match.group(1))
    return values


def _mentioned_dates(question: str) -> list[str]:
    import re

    values: list[str] = []
    patterns = (
        r"(?:before|after|on|between)\s+([A-Za-z]{3,9}\s+\d{1,2},\s+\d{4})",
        r"(?:before|after|on|between)\s+(\d{4}-\d{2}-\d{2})",
    )
    for pattern in patterns:
        for match in re.finditer(pattern, question or "", flags=re.I):
            parsed = parse_date(match.group(1))
            if parsed and parsed.isoformat() not in values:
                values.append(parsed.isoformat())
    return values


def build_ensi_metadata(
    records: list[dict[str, Any]],
    question: str,
    candidate_labels: list[str],
) -> dict[str, Any]:
    label_counts = Counter(
        normalize_space(row.get("label")) for row in records if normalize_space(row.get("label"))
    )
    user_counts = Counter(
        normalize_space(row.get("user_id")) for row in records if normalize_space(row.get("user_id"))
    )
    date_counts = Counter(
        normalize_space(row.get("date_raw")) for row in records if normalize_space(row.get("date_raw"))
    )
    date_iso_counts = Counter(
        normalize_space(row.get("date_iso")) for row in records if normalize_space(row.get("date_iso"))
    )
    month_counts = Counter(
        _month_key(normalize_space(row.get("date_iso")))
        for row in records
        if _month_key(normalize_space(row.get("date_iso")))
    )
    label_by_user = _nested_counter(
        (normalize_space(row.get("user_id")), normalize_space(row.get("label"))) for row in records
    )
    label_by_date = _nested_counter(
        (normalize_space(row.get("date_raw")), normalize_space(row.get("label"))) for row in records
    )
    label_by_date_iso = _nested_counter(
        (normalize_space(row.get("date_iso")), normalize_space(row.get("label"))) for row in records
    )
    label_by_month = _nested_counter(
        (_month_key(normalize_space(row.get("date_iso"))), normalize_space(row.get("label")))
        for row in records
    )
    mentioned_labels = _quoted_labels(question)
    mentioned_users = _mentioned_users(question)
    mentioned_dates = _mentioned_dates(question)
    focused: dict[str, Any] = {}
    if mentioned_labels:
        focused["mentioned_label_counts"] = {
            label: int(label_counts.get(label, 0)) for label in mentioned_labels
        }
        focused["mentioned_labels_by_user"] = {
            user: {label: int(label_by_user.get(user, {}).get(label, 0)) for label in mentioned_labels}
            for user in sorted(label_by_user)
        }
        focused["mentioned_labels_by_date_iso"] = {
            day: {label: int(label_by_date_iso.get(day, {}).get(label, 0)) for label in mentioned_labels}
            for day in sorted(label_by_date_iso)
        }
        focused["mentioned_labels_by_month"] = {
            month: {label: int(label_by_month.get(month, {}).get(label, 0)) for label in mentioned_labels}
            for month in sorted(label_by_month)
        }
    if mentioned_users:
        focused["mentioned_user_counts"] = {user: int(user_counts.get(user, 0)) for user in mentioned_users}
        focused["mentioned_users_label_counts"] = {
            user: label_by_user.get(user, {}) for user in mentioned_users
        }
    if mentioned_dates:
        focused["mentioned_date_iso_counts"] = {
            day: int(date_iso_counts.get(day, 0)) for day in mentioned_dates
        }

    return {
        "provenance": {
            "source_context_field": "context_window_text",
            "used_context_window_text_with_labels": False,
            "record_extraction_method": "LLM classification over unlabeled atomic instances",
            "index_schema": "[entity][oolong_instance][label: value]",
            "retrieval_strategy": "all_records",
        },
        "inventory": {
            "total_index_entries": len(records),
            "nonempty_label_entries": sum(bool(normalize_space(row.get("label"))) for row in records),
            "candidate_labels": candidate_labels,
            "distinct_users": len(user_counts),
            "distinct_dates": len(date_counts),
            "distinct_months": len(month_counts),
        },
        "label_counts": _sorted_counter(label_counts),
        "user_counts": _sorted_counter(user_counts),
        "date_counts": _sorted_counter(date_counts),
        "date_iso_counts": _sorted_counter(date_iso_counts),
        "month_counts": _sorted_counter(month_counts),
        "label_counts_by_user": label_by_user,
        "label_counts_by_date": label_by_date,
        "label_counts_by_date_iso": label_by_date_iso,
        "label_counts_by_month": label_by_month,
        "query_mentions": {
            "labels": mentioned_labels,
            "users": mentioned_users,
            "dates_iso": mentioned_dates,
        },
        "query_focused_statistics": focused,
    }


def _answer_format(answer_type: Any) -> str:
    answer_type = str(answer_type or "")
    if answer_type == "ANSWER_TYPE.LABEL":
        return "Return exactly: Label: <label>"
    if answer_type == "ANSWER_TYPE.USER":
        return "Return exactly: User: <user_id>"
    if answer_type == "ANSWER_TYPE.DATE":
        return "Return exactly: Date: <date>"
    if answer_type == "ANSWER_TYPE.NUMERIC":
        return "Return exactly: Answer: <integer>"
    return "Return exactly: Answer: <answer>"


def _sliders_evaluation_question(row: dict[str, Any]) -> str:
    context_prefix = str(row.get("context_window_text", "")).split("\n\nDate:", 1)[0]
    question = context_prefix
    question += f"\n\nThe question is: {row.get('question')}."
    question += (
        "The date, user id and instance text or messages text could be duplicate, "
        "but they should be considered as unique. Do not try to remove any instance "
        "when getting the answer."
    )
    return question


def _answer_one(
    client: OpenAIResponsesClient,
    item: dict[str, Any],
    context_records: list[dict[str, Any]],
    context_meta: dict[str, Any],
) -> dict[str, Any]:
    row = item.get("row", item)
    metadata = build_ensi_metadata(
        records=context_records,
        question=str(row.get("question", "")),
        candidate_labels=[str(value) for value in context_meta.get("candidate_labels", [])],
    )
    prompt = (
        f"ORIGINAL QUESTION:\n{row.get('question', '')}\n\n"
        "TASK METADATA:\n"
        + json.dumps(
            {
                "dataset": row.get("dataset"),
                "task_group": row.get("task_group"),
                "task": row.get("task"),
                "answer_type": row.get("answer_type"),
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n\nRETRIEVED ENSI METADATA:\n"
        + json.dumps(metadata, ensure_ascii=False, indent=2)
        + f"\n\nOUTPUT FORMAT:\n{_answer_format(row.get('answer_type'))}\n"
        "Return only that one line."
    )
    answer = client.text(
        "answer",
        system=ANSWER_SYSTEM,
        user=prompt,
        metadata={"stage": "oolong_answer", "query_id": str(row.get("id", ""))},
    )
    compact_row = {
        key: value
        for key, value in row.items()
        if key not in {"context_window_text", "context_window_text_with_labels"}
    }
    return {
        "selected_query_index": item.get("selected_query_index"),
        "run_query_index": item.get("run_query_index"),
        "source_split_index": item.get("source_split_index"),
        "id": row.get("id"),
        "context_window_id": str(item.get("context_window_id")),
        "dataset": row.get("dataset"),
        "context_len": row.get("context_len"),
        "task_group": row.get("task_group"),
        "task": row.get("task"),
        "answer_type": row.get("answer_type"),
        "question": row.get("question"),
        "gold_answer": row.get("answer"),
        "predicted_answer": normalize_space(answer),
        "evaluation_question": _sliders_evaluation_question(row),
        "num_records": len(context_records),
        "retrieved_ensi_metadata": metadata,
        "answer_prompt": prompt,
        "row": compact_row,
    }


def run_querywise_qa(config: dict[str, Any]) -> Path:
    """Run complete QA independently and sequentially for each selected query."""
    work_dir = resolve_work_dir(config)
    step0_download(config)
    rows = load_jsonl(work_dir / "selected_queries.jsonl")
    query_runs_dir = work_dir / "query_runs"
    prediction_dir = work_dir / "predictions"
    query_runs_dir.mkdir(parents=True, exist_ok=True)
    prediction_dir.mkdir(parents=True, exist_ok=True)

    resume = bool(config.get("execution", {}).get("resume", True))
    qa_signature = {
        "execution_mode": "strict_querywise",
        "record_extractor_model": config["models"]["record_extractor"]["model"],
        "answer_model": config["models"]["answer"]["model"],
        "retrieval_strategy": config.get("embedding", {}).get(
            "retrieval_strategy", "all_records"
        ),
    }
    completed: dict[int, dict[str, Any]] = {}
    client: OpenAIResponsesClient | None = None

    for row in tqdm(rows, desc="Running strict query-wise OOLONG QA"):
        index = int(row.get("selected_query_index", row.get("run_query_index", 0)))
        query_dir = query_runs_dir / f"query_{index:06d}"
        query_dir.mkdir(parents=True, exist_ok=True)
        prediction_path = prediction_dir / f"query_{index:06d}.json"

        if resume and prediction_path.exists():
            cached = read_json(prediction_path)
            cache_matches_query = (
                cached.get("id") == row.get("id")
                and cached.get("question") == row.get("question")
                and str(cached.get("context_window_id")) == str(row.get("context_window_id"))
            )
            if (
                cached.get("qa_execution_mode") == "strict_querywise"
                and cached.get("qa_signature") == qa_signature
                and cache_matches_query
            ):
                completed[index] = cached
                continue

        passages, context_meta = _build_passages_for_query(row)
        write_jsonl(query_dir / "passages.jsonl", passages)
        write_json(query_dir / "context.json", context_meta)

        if client is None:
            client = OpenAIResponsesClient(config)
        records = _build_records_for_query(
            config,
            client,
            passages,
            context_meta,
            query_dir / "records.jsonl",
        )
        item = {
            "selected_query_index": row.get("selected_query_index"),
            "run_query_index": row.get("run_query_index"),
            "source_split_index": row.get("source_split_index"),
            "context_window_id": str(row.get("context_window_id")),
            "row": row,
        }
        prediction = _answer_one(client, item, records, context_meta)
        prediction["qa_execution_mode"] = "strict_querywise"
        prediction["qa_signature"] = qa_signature
        write_json(prediction_path, prediction)
        completed[index] = prediction

    predictions = sorted(completed.values(), key=lambda row: int(row.get("run_query_index", 0)))
    if len(predictions) != len(rows):
        raise RuntimeError(
            f"QA completed {len(predictions)} predictions for {len(rows)} selected queries."
        )
    output = work_dir / "predictions.jsonl"
    write_jsonl(output, predictions)
    write_json(
        work_dir / "qa_manifest.json",
        {
            "qa_execution_mode": "strict_querywise",
            "query_order": "run_query_index ascending",
            "selected_count": len(rows),
            "prediction_count": len(predictions),
            "scoring_performed": False,
            "qa_signature": qa_signature,
            "config": public_config_snapshot(config),
        },
    )
    print(f"QA complete: wrote {len(predictions)} predictions to {output}")
    print("No scoring was performed. Run 04_score_oolong.py after QA is complete.")
    return output


def step3_run_qa(config: dict[str, Any]) -> Path:
    work_dir = resolve_work_dir(config)
    query_map = load_jsonl(work_dir / "query_passage_map.jsonl")
    records = load_jsonl(work_dir / "records" / "oolong_records.jsonl")
    contexts = {str(row.get("context_window_id")): row for row in load_jsonl(work_dir / "contexts.jsonl")}
    records_by_context: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        records_by_context[str(record.get("context_window_id"))].append(record)

    prediction_dir = work_dir / "predictions"
    prediction_dir.mkdir(parents=True, exist_ok=True)
    resume = bool(config.get("execution", {}).get("resume", True))
    completed: dict[int, dict[str, Any]] = {}
    pending: list[dict[str, Any]] = []
    for item in query_map:
        index = int(item.get("selected_query_index", item.get("run_query_index", 0)))
        trace_path = prediction_dir / f"query_{index:06d}.json"
        if resume and trace_path.exists():
            completed[index] = read_json(trace_path)
        else:
            pending.append(item)

    client = OpenAIResponsesClient(config) if pending else None
    workers = int(config.get("execution", {}).get("answer_workers", 4))
    if pending:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = {}
            for item in pending:
                context_id = str(item.get("context_window_id"))
                future = pool.submit(
                    _answer_one,
                    client,
                    item,
                    records_by_context.get(context_id, []),
                    contexts.get(context_id, {}),
                )
                futures[future] = item
            for future in tqdm(as_completed(futures), total=len(futures), desc="Answering OOLONG queries"):
                result = future.result()
                result["qa_execution_mode"] = "stagewise_context_reuse"
                index = int(result["selected_query_index"])
                write_json(prediction_dir / f"query_{index:06d}.json", result)
                completed[index] = result

    predictions = sorted(completed.values(), key=lambda row: int(row.get("run_query_index", 0)))
    output = work_dir / "predictions.jsonl"
    write_jsonl(output, predictions)
    print(f"Step 3: wrote {len(predictions)} predictions to {output}")
    return output


def step4_score(config: dict[str, Any]) -> Path:
    work_dir = resolve_work_dir(config)
    predictions = load_jsonl(work_dir / "predictions.jsonl")
    require_complete_qa = bool(config.get("evaluation", {}).get("require_complete_qa", True))
    if require_complete_qa:
        selected_path = work_dir / "selected_queries.jsonl"
        if not selected_path.exists():
            raise RuntimeError(
                "selected_queries.jsonl is missing. Run 03_run_oolong_qa.py before evaluation."
            )
        selected = load_jsonl(selected_path)
        expected_indices = {
            int(row.get("selected_query_index", row.get("run_query_index", 0))) for row in selected
        }
        prediction_indices = {
            int(row.get("selected_query_index", row.get("run_query_index", 0)))
            for row in predictions
        }
        if len(predictions) != len(selected) or prediction_indices != expected_indices:
            raise RuntimeError(
                "QA is incomplete: evaluation requires exactly one prediction for every "
                f"selected query ({len(predictions)} predictions, {len(selected)} selected)."
            )
        non_querywise = [
            row
            for row in predictions
            if row.get("qa_execution_mode") != "strict_querywise"
        ]
        if non_querywise:
            raise RuntimeError(
                f"{len(non_querywise)} predictions were not produced by strict query-wise QA. "
                "Rerun 03_run_oolong_qa.py before evaluation."
            )

    score_dir = work_dir / "scores"
    score_dir.mkdir(parents=True, exist_ok=True)
    resume = bool(config.get("execution", {}).get("resume", True))
    run_hard_judge = bool(config.get("evaluation", {}).get("run_hard_judge", True))
    evaluation_signature = {
        "judge_model": config["models"]["judge"]["model"],
        "numeric_extractor_model": config["models"]["numeric_extractor"]["model"],
        "run_hard_judge": run_hard_judge,
        "prompt_source": "stanford-oval/sliders@b66094d",
    }
    completed: dict[int, dict[str, Any]] = {}
    pending: list[dict[str, Any]] = []
    for prediction in predictions:
        index = int(prediction.get("selected_query_index", prediction.get("run_query_index", 0)))
        score_path = score_dir / f"query_{index:06d}.json"
        if resume and score_path.exists():
            cached = read_json(score_path)
            cache_matches_prediction = (
                cached.get("predicted_answer") == prediction.get("predicted_answer")
                and cached.get("gold_answer") == prediction.get("gold_answer")
            )
            cache_matches_evaluation = cached.get("evaluation_signature") == evaluation_signature
            if cache_matches_prediction and cache_matches_evaluation:
                completed[index] = cached
                continue
        pending.append(prediction)

    client = OpenAIResponsesClient(config) if pending else None
    workers = int(config.get("execution", {}).get("evaluation_workers", 4))
    if pending:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = {
                pool.submit(
                    evaluate_prediction,
                    client,
                    prediction,
                    run_hard_judge=run_hard_judge,
                ): prediction
                for prediction in pending
            }
            for future in tqdm(
                as_completed(futures), total=len(futures), desc="Scoring with Sliders protocol"
            ):
                result = future.result()
                result["evaluation_signature"] = evaluation_signature
                index = int(result.get("selected_query_index", result.get("run_query_index", 0)))
                write_json(score_dir / f"query_{index:06d}.json", result)
                completed[index] = result

    scored = sorted(completed.values(), key=lambda row: int(row.get("run_query_index", 0)))
    write_jsonl(work_dir / "scored_predictions.jsonl", scored)
    expected_groups = [str(name) for name in config.get("evaluation", {}).get("report_task_groups", [])]
    metrics = compute_metrics(scored, expected_groups=expected_groups)
    metrics["models"] = {
        "record_extractor": config["models"]["record_extractor"]["model"],
        "answer": config["models"]["answer"]["model"],
        "judge": config["models"]["judge"]["model"],
        "numeric_extractor": config["models"]["numeric_extractor"]["model"],
    }
    metrics["work_dir"] = str(work_dir)
    output = work_dir / "metrics.json"
    write_json(output, metrics)
    write_json(
        work_dir / "evaluation_manifest.json",
        {
            "qa_execution_modes": sorted(
                {str(row.get("qa_execution_mode", "unknown")) for row in predictions}
            ),
            "evaluated_prediction_count": len(scored),
            "evaluation_signature": evaluation_signature,
            "metrics_path": str(output),
        },
    )
    (work_dir / "metrics.md").write_text(metrics_markdown(metrics), encoding="utf-8")

    rendered = "N/A" if metrics["accuracy_percent"] is None else f"{metrics['accuracy_percent']:.2f}%"
    print(f"Step 4: overall Sliders-compatible accuracy = {rendered}")
    for name, group in metrics["by_task_group"].items():
        percent = group["accuracy_percent"]
        value = "N/A" if percent is None else f"{percent:.2f}%"
        print(f"  {name}: {value} (n={group['n']})")
    print(f"Metrics: {output}")
    return output


STEP_FUNCTIONS = {
    0: step0_download,
    1: step1_build_passages,
    2: step2_build_records,
    3: step3_run_qa,
    4: step4_score,
}
