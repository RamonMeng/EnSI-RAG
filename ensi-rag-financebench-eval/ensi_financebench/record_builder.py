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
    cleaned = str(text).replace("\u00a0", " ")
    for ch in ["\u200b", "\u200c", "\u200d", "\ufeff"]:
        cleaned = cleaned.replace(ch, " ")
    return " ".join(cleaned.strip().split())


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


def order_companies_for_passage(passage: Dict[str, Any], companies: List[str]) -> List[str]:
    """Put the benchmark/source document company first while preserving all aliases.

    Some filings contain a former registrant name before the current name. Retrieval
    must still match every alias, but the inspectable entity/index key should use the
    company name supplied by Loong whenever possible.
    """
    preferred: List[str] = []
    raw_source_names = passage.get("source_doc_names", [])
    if isinstance(raw_source_names, str):
        raw_source_names = [raw_source_names]
    if isinstance(raw_source_names, list):
        preferred.extend(str(x) for x in raw_source_names if normalize_space(x))
    source_name = normalize_space(passage.get("source_doc_name", ""))
    if source_name:
        preferred.append(source_name)

    out: List[str] = []
    seen = set()
    for name in preferred + list(companies):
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


def is_sentence_like_metric(metric: str) -> bool:
    metric = normalize_space(metric)
    words = re.findall(r"[A-Za-z]+", metric)
    if len(metric) > 180 or len(words) > 28:
        return True
    if len(words) >= 12 and re.search(
        r"\b(?:the|this|company|we|entered|agreed|recognized|represents|pursuant|during|following|issued|recorded|was|were|is|are|has|have|will|may)\b",
        metric,
        flags=re.I,
    ):
        return True
    return False


def is_valid_metric(metric: str) -> bool:
    metric = normalize_space(metric).rstrip(" (")
    key = normalize_key(metric)
    if not metric or not key:
        return False
    if key in {"note", "notes", "page", "table", "amount", "total"}:
        return False
    if is_sentence_like_metric(metric):
        return False
    return True


def sanitize_years(years: List[int]) -> List[int]:
    """Keep a compact reporting-year cluster and reject narrative date explosions."""
    years = sorted(set(int(y) for y in years if 1900 <= int(y) <= 2100), reverse=True)
    if not years:
        return []
    latest = years[0]
    compact = [y for y in years if latest - 5 <= y <= latest + 1]
    return sorted(compact[:6], reverse=True)


def reporting_years_for_passage(passage: Dict[str, Any]) -> List[int]:
    """Return actual reporting years and reject maturity/payment bucket years."""
    preferred = clean_year_list(passage.get("reporting_years", []))
    raw = preferred or clean_year_list(passage.get("year", []))
    if not raw:
        return []

    title = normalize_space(passage.get("title", ""))
    header = normalize_space(passage.get("original_table_header_context", ""))
    probe = f"{title} {header}"
    schedule_like = bool(re.search(
        r"(?i)\b(?:maturit(?:y|ies)|future\s+minimum|contractual\s+obligations|"
        r"lease\s+payments|thereafter|amortization\s+schedule)\b",
        probe,
    ))
    anchors = [int(y) for y in re.findall(
        r"(?i)\b(?:as\s+of|at)\s+(?:[A-Za-z]+\s+\d{1,2},?\s+)?((?:19|20)\d{2})\b",
        probe,
    )]
    if schedule_like:
        if anchors:
            return [anchors[0]]
        return [min(raw)]

    if anchors:
        anchor = anchors[0]
        filtered = [y for y in raw if y <= anchor and y >= anchor - 5]
        if filtered:
            return sorted(set(filtered), reverse=True)[:6]
        return [anchor]
    return sanitize_years(raw)


def corrected_metric_hierarchy(passage: Dict[str, Any], metric: str) -> List[str]:
    """Defensively repair stale hierarchy stored by older passage builders."""
    label = normalize_space(passage.get("metric_row_label", "")) or normalize_space(metric).split(" / ")[-1]
    key = normalize_key(label).replace(" ", "")

    explicit = [
        ("operatingactivities", "Cash flows from operating activities"),
        ("investingactivities", "Cash flows from investing activities"),
        ("financingactivities", "Cash flows from financing activities"),
    ]
    if any(token in key for token in ["netcashprovidedby", "netcashusedin", "netcashprovidedbyusedin"]):
        for token, section in explicit:
            if token in key:
                return [section]

    if (
        key in {"totalassets", "totalliabilities", "cashatbeginningofperiod", "cashatendofperiod", "netchangeincash"}
        or key.startswith("totalliabilitiesand")
        or ("cash" in key and ("atbeginningofperiod" in key or "atendofperiod" in key))
        or key.startswith("netincreasedecreaseincash")
    ):
        return []

    raw = passage.get("metric_hierarchy", [])
    if isinstance(raw, str):
        raw = [raw]
    if not isinstance(raw, list):
        return []
    return [normalize_space(x) for x in raw if normalize_space(x)]


def canonical_record_metric(passage: Dict[str, Any], metric: str) -> str:
    """Build a clean association name from the row label and corrected hierarchy."""
    label = normalize_space(passage.get("metric_row_label", ""))
    if not label:
        label = normalize_space(metric).split(" / ")[-1]
    hierarchy = corrected_metric_hierarchy(passage, metric)
    if hierarchy and normalize_key(hierarchy[-1]) not in normalize_key(label):
        return f"{hierarchy[-1]} / {label}"
    return label or normalize_space(metric)


def normalized_metric_unit_context(passage: Dict[str, Any], metric: str) -> Tuple[str, str, str]:
    """Resolve monetary, share-count and per-share exceptions per metric row."""
    unit = normalize_space(passage.get("unit", ""))
    scale = normalize_space(passage.get("scale", ""))
    note = normalize_space(passage.get("unit_scale_note", ""))
    key = normalize_key(metric)
    note_key = normalize_key(note)

    per_share = "per share" in key or re.search(r"\beps\b", key, flags=re.I) is not None
    share_count = bool(re.search(
        r"(?i)\b(?:weighted average .*shares|shares? outstanding|number of shares|units outstanding)\b",
        metric,
    ))
    if per_share:
        return ("USD per share" if unit.upper() == "USD" or "$" in str(passage.get("original_metric_row_text", "")) else unit, "", note)
    if share_count:
        return ("shares", "", note)

    if unit == "shares where applicable":
        unit = "USD" if scale else ""
    if scale and ("except share" in note_key or "except per share" in note_key) and not unit:
        unit = "USD"
    return unit, scale, note


def infer_statement_type(title: Any) -> str:
    key = normalize_key(title)
    if "cash flow" in key:
        return "cash_flow_statement"
    if "balance sheet" in key or "financial position" in key or "assets liabilities" in key:
        return "balance_sheet"
    if "operations" in key or "income" in key or "loss" in key:
        return "income_statement"
    if "equity" in key or "deficit" in key or "corpus" in key:
        return "equity_statement"
    return "financial_table"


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
    unit, scale, unit_scale_note = normalized_metric_unit_context(passage, metric)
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
        "statement_type": infer_statement_type(passage.get("title", "")),
        "financial_search_text": " | ".join(
            x for x in [
                normalize_space(metric),
                normalize_space(passage.get("metric_row_label", "")),
                normalize_space(passage.get("title", "")),
                " / ".join(corrected_metric_hierarchy(passage, metric)),
            ] if x
        ),
        "index_key": f"[{entity}][financial_statement_year][{association_text}]: {passage_id}",
        # Kept for financial-specific matching/debugging. The unified retriever may use these
        # as optional constraints, but the conceptual entity is now year + company.
        "year": year,
        "reporting_years": reporting_years_for_passage(passage),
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
        "metric_hierarchy": corrected_metric_hierarchy(passage, metric),
        "metric_row_label": passage.get("metric_row_label", metric),
        "original_table_header_context": passage.get("original_table_header_context", ""),
        "original_metric_row_text": passage.get("original_metric_row_text", ""),
        "unit": unit,
        "scale": scale,
        "unit_scale_note": unit_scale_note,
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
        companies = order_companies_for_passage(passage, companies)
        years = reporting_years_for_passage(passage)
        metrics = (
            clean_metric_list(passage.get("metrics", []))
            or clean_metric_list(passage.get("metric", ""))
            or infer_metrics_from_row_passage_text(passage.get("text", ""))
        )
        metrics = [canonical_record_metric(passage, m.rstrip(" (")) for m in metrics if is_valid_metric(m)]
        metrics = clean_metric_list(metrics)
        ptype = str(passage.get("passage_type", ""))

        if not passage_id or not companies:
            skipped.append({"passage_id": passage_id, "reason": "missing passage_id/company", "passage_type": ptype})
            continue

        if ptype == "financial_metric_row" and (not years or not metrics):
            skipped.append({
                "passage_id": passage_id,
                "reason": "invalid/missing reporting years or metric label",
                "passage_type": ptype,
                "raw_years": passage.get("year", []),
                "raw_metric": passage.get("metric", ""),
            })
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
                    association_value="",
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
                "index_structure": "[year + company][financial_statement_year][metric] -> row passage_id",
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
