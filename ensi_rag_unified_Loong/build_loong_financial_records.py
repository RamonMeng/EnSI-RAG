from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
from typing import Any, Dict, Iterable, List, Tuple

try:
    from tqdm import tqdm
except Exception:  # pragma: no cover
    def tqdm(x, **kwargs):
        return x


DEFAULT_PASSAGES_PATH = "data/loong_financial/passages.jsonl"
DEFAULT_OUTPUT_DIR = "data/loong_financial/records"


def normalize_space(text: Any) -> str:
    if text is None:
        return ""
    return " ".join(str(text).replace("\u00a0", " ").strip().split())


def normalize_key(text: Any) -> str:
    text = normalize_space(text).lower()
    text = text.replace("&", " and ")
    text = re.sub(r"[^a-z0-9]+", " ", text)
    return " ".join(text.split())


def normalize_company_key(text: Any) -> str:
    key = normalize_key(text)
    key = re.sub(r"\bincorporated\b", "inc", key)
    key = re.sub(r"\bcorporation\b", "corp", key)
    key = re.sub(r"\blimited\b", "ltd", key)
    return " ".join(key.split())


def make_hash(text: str, length: int = 16) -> str:
    return hashlib.md5(text.encode("utf-8")).hexdigest()[:length]


def load_jsonl(path: str) -> List[Dict[str, Any]]:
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


def write_jsonl(path: str, records: Iterable[Dict[str, Any]]) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def clean_company_list(value: Any) -> List[str]:
    if isinstance(value, str):
        value = [value]
    if not isinstance(value, list):
        return []
    out: List[str] = []
    seen = set()
    for name in value:
        name = normalize_space(name).strip(" .,:;\"'")
        key = normalize_company_key(name)
        if name and key and key not in seen:
            seen.add(key)
            out.append(name)
    return out


def clean_year_list(value: Any) -> List[int]:
    years: List[int] = []
    if isinstance(value, (int, float)):
        value = [value]
    if isinstance(value, str):
        value = re.findall(r"(?:19|20)\d{2}", value)
    if not isinstance(value, list):
        return years
    for item in value:
        try:
            year = int(str(item).strip())
        except Exception:
            continue
        if 1900 <= year <= 2100 and year not in years:
            years.append(year)
    return years


def clean_metric_list(value: Any) -> List[str]:
    if isinstance(value, str):
        value = [value]
    if not isinstance(value, list):
        return []
    out: List[str] = []
    seen = set()
    for metric in value:
        metric = normalize_space(metric).strip(" .,:;\"'")
        key = normalize_key(metric)
        if not metric or not key or key in seen:
            continue
        seen.add(key)
        out.append(metric)
    return out


def infer_metrics_from_row_passage_text(text: str) -> List[str]:
    metrics: List[str] = []
    for line in str(text or "").splitlines():
        line_n = normalize_space(line)
        upper = line_n.upper()
        if upper.startswith("METRIC_SEARCH_LABEL:"):
            metrics.append(normalize_space(line_n.split(":", 1)[1]))
        elif upper.startswith("METRIC_ROW_LABEL:"):
            metrics.append(normalize_space(line_n.split(":", 1)[1]))
    return clean_metric_list(metrics)


def build_entity_aliases(year: int, companies: List[str]) -> List[str]:
    aliases: List[str] = []
    seen = set()
    for company in companies:
        entity = normalize_space(f"{year} {company}")
        key = normalize_key(entity)
        if entity and key not in seen:
            seen.add(key)
            aliases.append(entity)
    return aliases


def make_record_id(dataset_type: str, entity: str, association_name: str, passage_id: str) -> str:
    raw = json.dumps(
        {
            "dataset_type": dataset_type,
            "entity": entity,
            "association_name": association_name,
            "passage_id": passage_id,
        },
        sort_keys=True,
        ensure_ascii=False,
    )
    return "finrec_" + make_hash(raw, 16)


def make_record(
    passage: Dict[str, Any],
    *,
    entity: str,
    entity_aliases: List[str],
    association_kind: str,
    association_name: str,
    association_value: str,
    year: int,
    company_aliases: List[str],
    metric: str,
) -> Dict[str, Any]:
    passage_id = normalize_space(passage.get("passage_id", ""))
    record_id = make_record_id("financial", entity, association_name + "\t" + association_value, passage_id)
    association_text = f"{association_name}: {association_value}" if association_value else association_name
    return {
        "record_id": record_id,
        "dataset_type": "financial",
        "passage_id": passage_id,
        "passage_type": passage.get("passage_type", ""),
        "entity": entity,
        "entity_names": entity_aliases,
        "entity_aliases": entity_aliases,
        "entity_norms": [normalize_key(x) for x in entity_aliases if normalize_key(x)],
        "entity_type": "financial_statement_year",
        "association_kind": association_kind,
        "association_name": association_name,
        "association_norm": normalize_key(association_name),
        "association_value": association_value,
        "association_value_norm": normalize_key(association_value),
        "association_text": association_text,
        "index_key": f"[{entity}][financial_statement_year][{association_text}]: {passage_id}",
        # Kept for financial-specific matching/debugging. The unified retriever may use these
        # as optional constraints, but the conceptual entity is now year + company.
        "year": year,
        "company": company_aliases,
        "company_norms": [normalize_company_key(c) for c in company_aliases if normalize_company_key(c)],
        "metric": metric,
        "metric_norm": normalize_key(metric),
        "doc_id": passage.get("doc_id", ""),
        "source_doc_name": passage.get("source_doc_name", ""),
        "source_doc_names": passage.get("source_doc_names", []),
        "source_file": passage.get("source_file", ""),
        "title": passage.get("title", ""),
        "text": passage.get("text", ""),
        "source_query_indices": passage.get("source_query_indices", []),
        "source_row_indices": passage.get("source_row_indices", []),
        "table_id": passage.get("table_id", ""),
        "source_table_passage_id": passage.get("source_table_passage_id", ""),
        "table_start_line": passage.get("table_start_line"),
        "table_end_line": passage.get("table_end_line"),
        "row_start_line": passage.get("row_start_line"),
        "row_end_line": passage.get("row_end_line"),
        "metric_hierarchy": passage.get("metric_hierarchy", []),
        "metric_row_label": passage.get("metric_row_label", metric),
        "original_table_header_context": passage.get("original_table_header_context", ""),
        "original_metric_row_text": passage.get("original_metric_row_text", ""),
        "unit": passage.get("unit", ""),
        "scale": passage.get("scale", ""),
        "unit_scale_note": passage.get("unit_scale_note", ""),
        "values_in_index": False,
    }


def build_financial_records(passages_path: str, output_dir: str) -> Tuple[str, str]:
    """Build unified EnSI-style financial records.

    Meeting-update schema:
    - passage building remains financial-specific and keeps one row-level passage per table row;
    - entity is now year + company name, e.g. "2024 Apple Inc.";
    - association/property is only the metric/aspect, not year + metric;
    - values stay in original row passage text, never as index answers.
    """
    passages = load_jsonl(passages_path)
    os.makedirs(output_dir, exist_ok=True)
    records_path = os.path.join(output_dir, "records.jsonl")
    legacy_records_path = os.path.join(output_dir, "financial_records.jsonl")
    index_path = os.path.join(output_dir, "index.json")
    metadata_path = os.path.join(output_dir, "metadata.json")

    records: List[Dict[str, Any]] = []
    index: Dict[str, List[str]] = {}
    skipped: List[Dict[str, Any]] = []

    for passage in tqdm(passages, desc="Building financial records", unit="passage"):
        passage_id = normalize_space(passage.get("passage_id", ""))
        companies = clean_company_list(passage.get("company", []))
        years = clean_year_list(passage.get("year", []))
        metrics = (
            clean_metric_list(passage.get("metrics", []))
            or clean_metric_list(passage.get("metric", ""))
            or infer_metrics_from_row_passage_text(passage.get("text", ""))
        )
        ptype = str(passage.get("passage_type", ""))

        if not passage_id or not companies:
            skipped.append({"passage_id": passage_id, "reason": "missing passage_id/company", "passage_type": ptype})
            continue

        if ptype in {"financial_metadata", "financial_narrative_paragraph"} or not years or not metrics:
            # Broad content/metadata fallback. It stays query-visible but low-priority.
            entity_aliases = companies
            entity = companies[0]
            if ptype == "financial_metadata":
                association_kind = "property"
                association_name = "company metadata"
                association_value = "; ".join(companies)
            else:
                association_kind = "aspect"
                association_name = "content"
                association_value = normalize_space(passage.get("paragraph_text", passage.get("text", "")))[:1800] or "content"
            rec = make_record(
                passage,
                entity=entity,
                entity_aliases=entity_aliases,
                association_kind=association_kind,
                association_name=association_name,
                association_value=association_value,
                year=-1,
                company_aliases=companies,
                metric=association_name,
            )
            records.append(rec)
            index.setdefault(rec["index_key"], []).append(rec["record_id"])
            continue

        for year in years:
            entity_aliases = build_entity_aliases(year, companies)
            if not entity_aliases:
                continue
            entity = entity_aliases[0]
            for metric in metrics:
                rec = make_record(
                    passage,
                    entity=entity,
                    entity_aliases=entity_aliases,
                    association_kind="aspect",
                    association_name=metric,
                    association_value=metric,
                    year=year,
                    company_aliases=companies,
                    metric=metric,
                )
                records.append(rec)
                index.setdefault(rec["index_key"], []).append(rec["record_id"])

    write_jsonl(records_path, records)
    # Compatibility path for older commands; contents are identical to records.jsonl.
    write_jsonl(legacy_records_path, records)
    with open(index_path, "w", encoding="utf-8") as f:
        json.dump(index, f, indent=2, ensure_ascii=False)
    with open(metadata_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "dataset_type": "financial",
                "passages_path": passages_path,
                "num_passages": len(passages),
                "num_records": len(records),
                "num_skipped_passages": len(skipped),
                "skipped_examples": skipped[:20],
                "index_structure": "[year + company][financial_statement_year][metric/aspect] -> row passage_id",
                "entity_example": "2024 Apple Inc.",
                "values_in_index": False,
            },
            f,
            indent=2,
            ensure_ascii=False,
        )
    print(f"Wrote unified financial records: {records_path}")
    print(f"Compatibility copy: {legacy_records_path}")
    print(f"Wrote inspectable index: {index_path}")
    print(f"Passages: {len(passages)} | Records: {len(records)} | Skipped: {len(skipped)}")
    return records_path, index_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Build unified Loong Financial records from row-level metric passages.")
    parser.add_argument("--passages_path", type=str, default=DEFAULT_PASSAGES_PATH)
    parser.add_argument("--output_dir", type=str, default=DEFAULT_OUTPUT_DIR)
    args = parser.parse_args()
    build_financial_records(args.passages_path, args.output_dir)


if __name__ == "__main__":
    main()
