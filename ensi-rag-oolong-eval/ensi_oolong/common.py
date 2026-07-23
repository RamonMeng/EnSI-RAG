from __future__ import annotations

import ast
import json
import re
from collections.abc import Iterable, Iterator, Sequence
from datetime import date, datetime
from pathlib import Path
from typing import Any

INSTANCE_RE = re.compile(
    r"Date:\s*([^|\n]+?)\s*\|\|\s*User:\s*([^|\n]+?)\s*\|\|\s*"
    r"Instance:\s*(.*?)(?=(?:\nDate:)|\Z)",
    re.S | re.I,
)


def normalize_space(value: Any) -> str:
    return " ".join(str(value or "").replace("\u00a0", " ").strip().split())


def load_jsonl(path: str | Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with Path(path).open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            line = line.strip()
            if not line:
                continue
            try:
                item = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON at {path}:{line_number}: {exc}") from exc
            if not isinstance(item, dict):
                raise ValueError(f"Expected an object at {path}:{line_number}")
            rows.append(item)
    return rows


def write_jsonl(path: str | Path, rows: Iterable[dict[str, Any]]) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    temporary.replace(destination)


def write_json(path: str | Path, value: Any) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    temporary.replace(destination)


def read_json(path: str | Path) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as handle:
        value = json.load(handle)
    if not isinstance(value, dict):
        raise ValueError(f"Expected an object in {path}")
    return value


def parse_date(value: Any) -> date | None:
    text = normalize_space(value)
    if not text:
        return None
    formats = ("%b %d, %Y", "%B %d, %Y", "%m/%d/%Y", "%Y-%m-%d", "%b %Y", "%B %Y")
    for fmt in formats:
        try:
            return datetime.strptime(text, fmt).date()
        except ValueError:
            pass
    try:
        from dateutil import parser

        return parser.parse(text, fuzzy=True).date()
    except Exception:
        return None


def parse_instances(context: str) -> tuple[str, list[dict[str, Any]]]:
    matches = list(INSTANCE_RE.finditer(context or ""))
    if not matches:
        instances: list[dict[str, Any]] = []
        for index, line in enumerate((context or "").splitlines()):
            if "Instance:" not in line:
                continue
            date_match = re.search(r"Date:\s*([^|]+)", line, re.I)
            user_match = re.search(r"User:\s*([^|]+)", line, re.I)
            text_match = re.search(r"Instance:\s*(.*)$", line, re.I)
            date_raw = normalize_space(date_match.group(1) if date_match else "")
            parsed = parse_date(date_raw)
            instances.append(
                {
                    "local_instance_index": index,
                    "date_raw": date_raw,
                    "date_iso": parsed.isoformat() if parsed else "",
                    "user_id": normalize_space(user_match.group(1) if user_match else ""),
                    "text": normalize_space(text_match.group(1) if text_match else line),
                    "raw": line.strip(),
                }
            )
        prefix = context.split("Date:", 1)[0].strip() if "Date:" in context else ""
        return prefix, instances

    prefix = context[: matches[0].start()].strip()
    instances = []
    for index, match in enumerate(matches):
        date_raw = normalize_space(match.group(1))
        parsed = parse_date(date_raw)
        instances.append(
            {
                "local_instance_index": index,
                "date_raw": date_raw,
                "date_iso": parsed.isoformat() if parsed else "",
                "user_id": normalize_space(match.group(2)),
                "text": normalize_space(match.group(3)),
                "raw": match.group(0).strip(),
            }
        )
    return prefix, instances


def extract_labels(texts: Sequence[str]) -> list[str]:
    joined = "\n".join(text for text in texts if text)
    candidates: list[str] = []
    patterns = [
        r"labels?\s*(?:are|:)?\s*([^.\n]+)",
        r"one of the labels?\s*:\s*([^.\n]+)",
        r"classified as either\s+([^.\n]+)",
        r"classif(?:y|ied)\s+.*?\s+as\s+([^.\n]+)",
    ]
    for pattern in patterns:
        for match in re.finditer(pattern, joined, re.I):
            chunk = re.split(
                r"(?:You will|Give your|where answer|The question|\()",
                match.group(1),
                flags=re.I,
            )[0]
            for part in re.split(r"\s*,\s*|\s+or\s+|\s+and\s+", chunk):
                label = normalize_space(part.strip(" '\"`[](){}.:;"))
                if (
                    label
                    and len(label) <= 80
                    and not re.search(r"\b(answer|label|form|question)\b", label, re.I)
                ):
                    candidates.append(label)
    for match in re.finditer(r"label\s+['\"]([^'\"]+)['\"]", joined, re.I):
        candidates.append(normalize_space(match.group(1)))

    seen: set[str] = set()
    output: list[str] = []
    for candidate in candidates:
        key = candidate.casefold()
        if key and key not in seen:
            seen.add(key)
            output.append(candidate)
    return output


def chunks(values: Sequence[Any], size: int) -> Iterator[Sequence[Any]]:
    for index in range(0, len(values), size):
        yield values[index : index + size]


def gold_scalar(answer: Any) -> Any:
    if isinstance(answer, (list, tuple)):
        return answer[0] if answer else ""
    text = str(answer or "")
    if "datetime" in text:
        numbers = [int(item) for item in re.findall(r"\d+", text)]
        if len(numbers) >= 3:
            return date(numbers[0], numbers[1], numbers[2])
    try:
        parsed = ast.literal_eval(text)
        return parsed[0] if isinstance(parsed, (list, tuple)) and parsed else parsed
    except Exception:
        return text


def is_numeric_question(row: dict[str, Any]) -> bool:
    for key in ("evaluation_type", "answer_type"):
        value = row.get(key)
        if value is not None and "NUMERIC" in str(value).upper():
            return True
    return False


def task_group_name(value: Any) -> str:
    normalized = normalize_space(value).casefold()
    if "count" in normalized:
        return "counting"
    if "user" in normalized:
        return "user"
    if "time" in normalized:
        return "timeline"
    return normalized or "unknown"
