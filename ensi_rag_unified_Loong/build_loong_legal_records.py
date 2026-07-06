from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
from typing import Any, Dict, Iterable, List

try:
    from tqdm import tqdm
except Exception:  # pragma: no cover
    def tqdm(x, **kwargs):
        return x


DEFAULT_PASSAGES_PATH = "data/loong_legal_unified/passages.jsonl"
DEFAULT_OUTPUT_DIR = "data/loong_legal_unified/records"


def read_jsonl(path: str) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as f:
        for line_id, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON at {path}:{line_id}: {exc}") from exc
            if isinstance(obj, dict):
                rows.append(obj)
    return rows


def write_jsonl(path: str, rows: Iterable[Dict[str, Any]]) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def stable_hash(text: str, length: int = 12) -> str:
    return hashlib.md5(text.encode("utf-8")).hexdigest()[:length]


def normalize_space(text: Any) -> str:
    if text is None:
        return ""
    return re.sub(r"\s+", "", str(text)).strip()


def normalize_legal_type(text: Any) -> str:
    return normalize_space(text)


def normalize_category_value(text: Any) -> str:
    if text is None:
        return ""
    return re.sub(r"\s+", "", str(text)).strip()


def make_combined_case(sub_case: Any, subsub_case: Any) -> str:
    sub = normalize_category_value(sub_case)
    subsub = normalize_category_value(subsub_case)
    if sub and subsub:
        return f"{sub}-{subsub}"
    return ""


def split_multi_value(value: Any) -> List[str]:
    s = str(value or "").strip()
    if not s:
        return []
    parts = re.split(r"[，,、；;]", s)
    parts = [p.strip() for p in parts if p.strip()]
    values = [s]
    for p in parts:
        if p not in values:
            values.append(p)
    return values


def add_record(records: List[Dict[str, Any]], passage: Dict[str, Any], association_name: str, association_value: str) -> None:
    association_value = str(association_value or "").strip()
    if not association_value:
        return

    title = str(passage.get("title", "") or "")
    entity_type = normalize_legal_type(passage.get("legal_type", ""))
    association_text = f"{association_name}: {association_value}"
    passage_id = str(passage.get("passage_id", "") or "")
    record_id = "legal_record_" + stable_hash("||".join([passage_id, title, entity_type, association_text]))
    index_key = f"[{title}][{entity_type}][{association_text}]: {passage_id}"

    records.append({
        "record_id": record_id,
        "dataset_type": "legal",
        "passage_id": passage_id,
        "passage_type": passage.get("passage_type", "legal_metadata_content"),
        "query_index": passage.get("query_index"),
        "selected_query_index": passage.get("selected_query_index"),
        "query_id": passage.get("query_id"),
        "doc_order": passage.get("doc_order"),
        "doc_label": passage.get("doc_label"),
        "entity": title,
        "title": title,
        "entity_type": entity_type,
        "association_kind": "property",
        "association_name": association_name,
        "association_value": association_value,
        "association_text": association_text,
        "aspect_name": association_name,      # backward-compatible aliases
        "aspect_value": association_value,
        "aspect_text": association_text,
        "case": passage.get("case", ""),
        "sub_case": passage.get("sub_case", ""),
        "subsub_case": passage.get("subsub_case", ""),
        "combined_case": passage.get("combined_case", ""),
        "court": passage.get("court", ""),
        "legal_type": entity_type,
        "number": passage.get("number", ""),
        "result": passage.get("result", ""),
        "content": passage.get("content", ""),
        "text": passage.get("text", ""),
        "index_key": index_key,
        "index_entry": index_key,
    })


def build_legal_records(passages_path: str = DEFAULT_PASSAGES_PATH, output_dir: str = DEFAULT_OUTPUT_DIR) -> None:
    os.makedirs(output_dir, exist_ok=True)
    records_path = os.path.join(output_dir, "records.jsonl")
    legacy_records_path = os.path.join(output_dir, "legal_records.jsonl")
    debug_path = os.path.join(output_dir, "sample_index_entries.txt")

    passages = read_jsonl(passages_path)
    records: List[Dict[str, Any]] = []

    for passage in tqdm(passages, desc="Building legal metadata/property records", unit="passage"):
        add_record(records, passage, "case", normalize_category_value(passage.get("case", "")))

        for value in split_multi_value(passage.get("sub_case", "")):
            add_record(records, passage, "sub_case", normalize_category_value(value))

        for value in split_multi_value(passage.get("subsub_case", "")):
            add_record(records, passage, "subsub_case", normalize_category_value(value))

        combined_case = normalize_category_value(passage.get("combined_case", ""))
        if not combined_case:
            combined_case = make_combined_case(passage.get("sub_case", ""), passage.get("subsub_case", ""))
        add_record(records, passage, "combined_case", combined_case)

        add_record(records, passage, "court", str(passage.get("court", "")).strip())
        add_record(records, passage, "legal_type", normalize_legal_type(passage.get("legal_type", "")))
        add_record(records, passage, "number", str(passage.get("number", "")).strip())
        add_record(records, passage, "result", str(passage.get("result", "")).strip())
        add_record(records, passage, "title_signal", str(passage.get("title", "")).strip())

        all_meta = "；".join([
            f"case={passage.get('case', '')}",
            f"sub_case={passage.get('sub_case', '')}",
            f"subsub_case={passage.get('subsub_case', '')}",
            f"combined_case={combined_case}",
            f"court={passage.get('court', '')}",
            f"legal_type={normalize_legal_type(passage.get('legal_type', ''))}",
            f"number={passage.get('number', '')}",
            f"result={str(passage.get('result', '')).strip()}",
        ])
        add_record(records, passage, "metadata", all_meta)

        # Legal content is only a coarse fallback aspect under the new policy.
        content = str(passage.get("content", "") or "").strip()
        if content:
            add_record(records, passage, "content", content[:1800])

    write_jsonl(records_path, records)
    # Also write the legacy filename so old commands/debug scripts keep working.
    write_jsonl(legacy_records_path, records)
    with open(debug_path, "w", encoding="utf-8") as f:
        for r in records[:200]:
            f.write(r["index_key"] + "\n")

    print(f"Input passages: {len(passages)}")
    print(f"Legal records: {len(records)}")
    print(f"Records: {records_path}")
    print(f"Legacy records copy: {legacy_records_path}")
    print(f"Sample index entries: {debug_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Build Loong legal records in the unified EnSI schema.")
    parser.add_argument("--passages_path", type=str, default=DEFAULT_PASSAGES_PATH)
    parser.add_argument("--output_dir", type=str, default=DEFAULT_OUTPUT_DIR)
    args = parser.parse_args()
    build_legal_records(passages_path=args.passages_path, output_dir=args.output_dir)


if __name__ == "__main__":
    main()
