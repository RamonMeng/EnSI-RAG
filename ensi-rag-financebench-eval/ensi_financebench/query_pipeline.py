#!/usr/bin/env python3
"""Query-isolated FinanceBench adapter for the Loong Financial V3 pipeline.

This program packages the supplied Loong V3 implementation instead of replacing
its retrieval logic. Documents are preprocessed once into a persistent cache and
then reused by every FinanceBench question that references the same filing. For
every FinanceBench question it:

1. resolves the question's single filing and reuses/builds its document cache;
2. adapts the FinanceBench row to the Loong financial query schema;
3. calls the original Loong table locator and row-passage builder;
4. creates exactly one passage per natural paragraph outside tables, while
   tables continue to use the Loong row-level method;
5. calls the original Loong record/index builder;
6. extracts paragraph property/relation/aspect records without using the query;
7. calls the original Loong planner, retriever, financial reasoning and answer
   contract code; and
8. generates a separate evidence-grounded final justification for every answer;
9. writes per-query traces plus aggregate FinanceBench predictions.

Packaged method modules:
  ensi_financebench.passage_builder
  ensi_financebench.record_builder
  ensi_financebench.qa_engine

Default query source:
  https://huggingface.co/datasets/PatronusAI/financebench
  config=default, split=train (streamed; no local query database required)

Expected local full-filing layout:
  data/
    md/<doc_name>__<doc_link_hash>.md

The query manifest format produced by 00_download_convert_financebench_pdfs_to_md.py
is still supported as an optional offline override.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import time
import traceback
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

try:
    from tqdm import tqdm
except ImportError:  # pragma: no cover
    def tqdm(x, **kwargs):
        return x


SENTINEL_DOC_NAME = "__financebench_target__"


def normalize_space(value: Any) -> str:
    if value is None:
        return ""
    text = str(value).replace("\u00a0", " ")
    return " ".join(text.split())


def normalize_key(value: Any) -> str:
    text = normalize_space(value).lower().replace("&", " and ")
    return " ".join(re.sub(r"[^a-z0-9]+", " ", text).split())


def stable_hash(value: Any, length: int = 12) -> str:
    return hashlib.sha1(str(value).encode("utf-8")).hexdigest()[:length]


def safe_filename(value: Any, max_length: int = 100) -> str:
    text = re.sub(r"[^A-Za-z0-9._-]+", "_", normalize_space(value)).strip("._")
    return (text or "query")[:max_length]


def read_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                value = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON at {path}:{line_number}: {exc}") from exc
            if isinstance(value, dict):
                rows.append(value)
    return rows


def write_jsonl(path: Path, rows: Iterable[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2)


def first_jsonl(path: Path) -> Dict[str, Any]:
    if not path.exists():
        return {}
    rows = read_jsonl(path)
    return rows[0] if rows else {}


def parse_fiscal_year(value: Any) -> Optional[int]:
    match = re.search(r"(?:19|20)\d{2}", normalize_space(value))
    return int(match.group(0)) if match else None


def discover_loong_scripts_dir(explicit: Optional[str]) -> Path:
    # Kept for backward-compatible metadata. The GitHub-ready package vendors
    # the method modules under ensi_financebench and needs no Downloads folder.
    return Path(__file__).resolve().parent


def load_loong_modules(scripts_dir: Path) -> Tuple[Any, Any, Any]:
    from ensi_financebench import passage_builder as passage_module
    from ensi_financebench import qa_engine as qa_module
    from ensi_financebench import record_builder as record_module
    return passage_module, record_module, qa_module


def select_queries(query_manifest: Path, start: int, limit: Optional[int]) -> List[Dict[str, Any]]:
    rows = read_jsonl(query_manifest)
    if start < 0:
        raise ValueError("--start must be >= 0")
    selected = rows[start:] if limit is None else rows[start : start + limit]
    if not selected:
        raise ValueError(f"No FinanceBench queries selected from {query_manifest}")
    return [dict(row) for row in selected]


def financebench_doc_uid(row: Dict[str, Any]) -> str:
    existing = normalize_space(row.get("doc_uid"))
    if existing:
        return existing
    doc_name = safe_filename(row.get("doc_name") or "unknown_doc", 160)
    return f"{doc_name}__{stable_hash(row.get('doc_link', ''), 10)}"


def normalize_huggingface_row(row: Dict[str, Any], row_index: int) -> Dict[str, Any]:
    output = dict(row)
    output["row_index"] = int(row_index)
    output["doc_uid"] = financebench_doc_uid(output)
    return output


def load_huggingface_queries_via_datasets(
    *, dataset_name: str, config: str, split: str, start: int, limit: Optional[int]
) -> List[Dict[str, Any]]:
    """Stream rows without creating a local FinanceBench query database."""
    from datasets import load_dataset  # type: ignore

    stream = load_dataset(dataset_name, name=config or None, split=split, streaming=True)
    selected: List[Dict[str, Any]] = []
    stop = None if limit is None else start + limit
    for row_index, row in enumerate(stream):
        if row_index < start:
            continue
        if stop is not None and row_index >= stop:
            break
        selected.append(normalize_huggingface_row(dict(row), row_index))
    return selected


def load_huggingface_queries_via_api(
    *,
    dataset_name: str,
    config: str,
    split: str,
    start: int,
    limit: Optional[int],
    token: str,
) -> List[Dict[str, Any]]:
    """Dependency-free fallback using the official HF Datasets Server rows API."""
    selected: List[Dict[str, Any]] = []
    offset = start
    remaining = limit
    while remaining is None or remaining > 0:
        page_size = 100 if remaining is None else min(100, remaining)
        params = urllib.parse.urlencode(
            {
                "dataset": dataset_name,
                "config": config,
                "split": split,
                "offset": offset,
                "length": page_size,
            }
        )
        request = urllib.request.Request(
            f"https://datasets-server.huggingface.co/rows?{params}",
            headers={
                "Accept": "application/json",
                "User-Agent": "FinanceBench-Query-Isolated-Loong-V3/1.0",
                **({"Authorization": f"Bearer {token}"} if token else {}),
            },
        )
        last_error: Optional[Exception] = None
        payload: Dict[str, Any] = {}
        for attempt in range(4):
            try:
                with urllib.request.urlopen(request, timeout=120) as response:
                    payload = json.loads(response.read().decode("utf-8"))
                last_error = None
                break
            except Exception as exc:
                last_error = exc
                time.sleep(1.5 * (attempt + 1))
        if last_error is not None:
            raise last_error
        api_rows = payload.get("rows", [])
        if not api_rows:
            break
        for item in api_rows:
            row = item.get("row", {})
            row_index = item.get("row_idx", offset + len(selected))
            if isinstance(row, dict):
                selected.append(normalize_huggingface_row(row, int(row_index)))
        offset += len(api_rows)
        if remaining is not None:
            remaining -= len(api_rows)
        total = payload.get("num_rows_total")
        if len(api_rows) < page_size or (isinstance(total, int) and offset >= total):
            break
    return selected


def load_huggingface_queries_via_jsonl(
    *, dataset_name: str, start: int, limit: Optional[int], token: str
) -> List[Dict[str, Any]]:
    """Stable repository-file fallback for PatronusAI/financebench."""
    quoted_dataset = urllib.parse.quote(dataset_name, safe="/")
    url = (
        f"https://huggingface.co/datasets/{quoted_dataset}/resolve/main/"
        "financebench_merged.jsonl"
    )
    request = urllib.request.Request(
        url,
        headers={
            "Accept": "application/jsonl, application/json, text/plain",
            "User-Agent": "FinanceBench-Query-Isolated-Loong-V3/1.0",
            **({"Authorization": f"Bearer {token}"} if token else {}),
        },
    )
    last_error: Optional[Exception] = None
    raw = ""
    for attempt in range(4):
        try:
            with urllib.request.urlopen(request, timeout=120) as response:
                raw = response.read().decode("utf-8")
            last_error = None
            break
        except Exception as exc:
            last_error = exc
            time.sleep(1.5 * (attempt + 1))
    if last_error is not None:
        raise last_error

    stop = None if limit is None else start + limit
    selected: List[Dict[str, Any]] = []
    for row_index, line in enumerate(raw.splitlines()):
        if row_index < start:
            continue
        if stop is not None and row_index >= stop:
            break
        if not line.strip():
            continue
        row = json.loads(line)
        if isinstance(row, dict):
            selected.append(normalize_huggingface_row(row, row_index))
    return selected


def load_huggingface_queries(
    *,
    dataset_name: str,
    config: str,
    split: str,
    start: int,
    limit: Optional[int],
    token: str,
) -> Tuple[List[Dict[str, Any]], str]:
    datasets_error = ""
    try:
        rows = load_huggingface_queries_via_datasets(
            dataset_name=dataset_name,
            config=config,
            split=split,
            start=start,
            limit=limit,
        )
        if rows:
            return rows, "huggingface_streaming_datasets"
    except Exception as exc:
        datasets_error = str(exc)

    jsonl_error = ""
    try:
        rows = load_huggingface_queries_via_jsonl(
            dataset_name=dataset_name,
            start=start,
            limit=limit,
            token=token,
        )
    except Exception as exc:
        jsonl_error = str(exc)
        rows = []
    if rows:
        return rows, "huggingface_repository_jsonl"

    api_error = ""
    try:
        rows = load_huggingface_queries_via_api(
            dataset_name=dataset_name,
            config=config,
            split=split,
            start=start,
            limit=limit,
            token=token,
        )
    except Exception as exc:
        api_error = str(exc)
        raise RuntimeError(
            "Could not read FinanceBench online using datasets streaming, the official "
            "financebench_merged.jsonl repository file, or the HF rows API. "
            f"datasets error={datasets_error!r}; JSONL error={jsonl_error!r}; "
            f"rows API error={api_error!r}"
        ) from exc
    if not rows:
        raise ValueError(
            f"No online rows selected from {dataset_name}/{config}/{split} at start={start}, limit={limit}"
        )
    return rows, "huggingface_datasets_server_api"


def doc_manifest_index(data_dir: Path) -> Dict[str, Dict[str, Any]]:
    path = data_dir / "manifests" / "doc_manifest.jsonl"
    if not path.exists():
        return {}
    return {
        normalize_space(row.get("doc_uid")): row
        for row in read_jsonl(path)
        if normalize_space(row.get("doc_uid"))
    }


def path_candidates(raw_path: Any, data_dir: Path) -> List[Path]:
    text = normalize_space(raw_path)
    if not text:
        return []
    path = Path(text).expanduser()
    if path.is_absolute():
        return [path]
    return [data_dir / path, data_dir.parent / path, path]


def resolve_markdown_path(
    query: Dict[str, Any], data_dir: Path, docs_by_uid: Dict[str, Dict[str, Any]]
) -> Path:
    doc_uid = normalize_space(query.get("doc_uid"))
    doc_meta = docs_by_uid.get(doc_uid, {})
    candidates: List[Path] = []
    candidates.extend(path_candidates(query.get("md_path"), data_dir))
    candidates.extend(path_candidates(doc_meta.get("md_path"), data_dir))
    if doc_uid:
        candidates.append(data_dir / "md" / f"{doc_uid}.md")
        candidates.extend(sorted((data_dir / "md").glob(f"{doc_uid}*.md")))
    doc_name = normalize_space(query.get("doc_name") or doc_meta.get("doc_name"))
    if doc_name:
        candidates.append(data_dir / "md" / f"{doc_name}.md")
        candidates.extend(sorted((data_dir / "md").glob(f"{doc_name}*.md")))

    seen = set()
    for candidate in candidates:
        key = str(candidate)
        if key in seen:
            continue
        seen.add(key)
        if candidate.is_file():
            return candidate.resolve()
    raise FileNotFoundError(
        f"No Markdown filing found for doc_uid={doc_uid!r}, doc_name={doc_name!r}. "
        f"Expected a valid md_path or a file under {data_dir / 'md'}"
    )


def financebench_instruction(query: Dict[str, Any]) -> str:
    bits = [
        "Answer using only the query's specified FinanceBench filing.",
        "Preserve fiscal period, currency, sign, percentage, per-share status, and table scale.",
        "If calculation is required, derive it from the retrieved filing values.",
    ]
    question_type = normalize_space(query.get("question_type"))
    reasoning = normalize_space(query.get("question_reasoning"))
    if question_type:
        bits.append(f"FinanceBench question type: {question_type}.")
    if reasoning:
        bits.append(f"FinanceBench reasoning label: {reasoning}.")
    return " ".join(bits)


def build_adapter_row(query: Dict[str, Any]) -> Dict[str, Any]:
    qid = normalize_space(query.get("financebench_id")) or f"financebench_{query.get('row_index', 0)}"
    return {
        "id": qid,
        "type": "financial",
        "language": "en",
        "question": normalize_space(query.get("question")),
        "instruction": financebench_instruction(query),
        # The Loong adapter expects the field, but preprocessing never needs the
        # gold answer. Keep it blank so gold cannot enter any LLM prompt/cache.
        "answer": "",
        # This sentinel resolves to the only file in the private source folder.
        # It is replaced by the exact FinanceBench company before record build/QA.
        "doc": [SENTINEL_DOC_NAME],
        "set": "FinanceBench",
        "level": query.get("question_reasoning"),
    }


def strip_frontmatter(text: str) -> str:
    if not text.startswith("---"):
        return text
    match = re.match(r"^---\s*\n.*?\n---\s*\n", text, flags=re.DOTALL)
    return text[match.end() :] if match else text


def page_by_line(markdown: str) -> List[Optional[int]]:
    current: Optional[int] = None
    pages: List[Optional[int]] = []
    for line in markdown.splitlines():
        match = re.search(r"<!--\s*page:\s*(\d+)\s*-->", line, flags=re.I)
        if match:
            current = int(match.group(1))
        pages.append(current)
    return pages


def page_for_global_line(pages: Sequence[Optional[int]], line_number: Any) -> Optional[int]:
    try:
        index = int(line_number) - 1
    except Exception:
        return None
    return pages[index] if 0 <= index < len(pages) else None


def is_heading(line: str) -> bool:
    text = normalize_space(line)
    if not text:
        return False
    if text.startswith("#"):
        return True
    if re.match(r"(?i)^(?:item|part)\s+[0-9ivx]+[a-z]?\b", text):
        return True
    if re.match(r"(?i)^note\s+\d+[a-z]?(?:\s|[.:-])", text):
        return True
    letters = re.sub(r"[^A-Za-z]", "", text)
    return bool(
        5 <= len(text) <= 140
        and len(letters) >= 5
        and sum(char.isupper() for char in letters) / len(letters) >= 0.78
        and not text.endswith(".")
    )


def clean_heading(line: str) -> str:
    return normalize_space(re.sub(r"^#+\s*", "", line))[:240] or "Narrative filing content"


def is_table_line(line: str) -> bool:
    text = line.strip()
    if text.count("|") >= 2:
        return True
    return bool(text and re.fullmatch(r"\|?\s*[:|\- ]+\|?", text))


def table_source_line_numbers(markdown: str, table_passages: List[Dict[str, Any]]) -> set:
    """Return source lines owned by Loong table passages.

    Do not blindly exclude the entire LLM table span: heuristic spans can extend
    into prose below a table. Exclude aligned row lines plus lines that visibly
    carry Markdown/fixed-width table structure inside the selected spans.
    """
    lines = markdown.splitlines()
    excluded: set = set()
    spans: List[Tuple[int, int]] = []
    for passage in table_passages:
        try:
            start = int(passage.get("table_start_line"))
            end = int(passage.get("table_end_line"))
            spans.append((max(1, start), min(len(lines), end)))
        except Exception:
            pass
        try:
            row_start = int(passage.get("row_start_line"))
            row_end = int(passage.get("row_end_line") or row_start)
            excluded.update(range(row_start, row_end + 1))
        except Exception:
            pass

    for start, end in spans:
        for line_number in range(start, end + 1):
            raw = lines[line_number - 1]
            text = normalize_space(raw)
            numbers = re.findall(r"\(?-?\$?\d[\d,]*(?:\.\d+)?%?\)?", text)
            markdown_table = raw.count("|") >= 2
            table_separator = bool(re.fullmatch(r"\s*\|?\s*[:|\- ]+\|?\s*", raw))
            explicit_unit = bool(re.search(r"(?i)\bin (?:thousands|millions|billions)\b", text))
            numeric_table_line = len(numbers) >= 2 and len(text) <= 600
            if markdown_table or table_separator or explicit_unit or numeric_table_line:
                excluded.add(line_number)
    return excluded


def build_paragraph_passages(
    *,
    markdown: str,
    query: Dict[str, Any],
    source_file: str,
    table_passages: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """Create exactly one passage for each natural paragraph outside tables."""
    company = normalize_space(query.get("company")) or normalize_space(query.get("doc_name"))
    doc_uid = normalize_space(query.get("doc_uid")) or stable_hash(source_file)
    doc_period = parse_fiscal_year(query.get("doc_period"))
    row_index = int(query.get("row_index", 0) or 0)
    lines = markdown.splitlines()
    excluded_lines = table_source_line_numbers(markdown, table_passages)

    frontmatter_lines: set = set()
    if lines and lines[0].strip() == "---":
        for index in range(1, len(lines)):
            frontmatter_lines.add(index + 1)
            if lines[index].strip() == "---":
                frontmatter_lines.add(1)
                break

    heading = "Narrative filing content"
    page: Optional[int] = None
    paragraph_lines: List[str] = []
    paragraph_heading = heading
    paragraph_page: Optional[int] = None
    paragraph_start_line: Optional[int] = None
    paragraphs: List[Tuple[str, Optional[int], int, int, str]] = []

    def flush(end_line: int) -> None:
        nonlocal paragraph_lines, paragraph_start_line
        paragraph = normalize_space(" ".join(paragraph_lines))
        if paragraph and paragraph_start_line is not None:
            paragraphs.append(
                (paragraph_heading, paragraph_page, paragraph_start_line, end_line, paragraph)
            )
        paragraph_lines = []
        paragraph_start_line = None

    for line_number, raw_line in enumerate(lines, start=1):
        if line_number in frontmatter_lines:
            continue
        page_match = re.search(r"<!--\s*page:\s*(\d+)\s*-->", raw_line, flags=re.I)
        if page_match:
            flush(line_number - 1)
            page = int(page_match.group(1))
            continue
        if is_heading(raw_line):
            flush(line_number - 1)
            heading = clean_heading(raw_line)
            continue
        if line_number in excluded_lines or is_table_line(raw_line):
            flush(line_number - 1)
            continue
        if not raw_line.strip():
            flush(line_number - 1)
            continue
        new_list_item = bool(re.match(r"^\s*(?:[-*+] |\d+[.)] )", raw_line))
        if new_list_item and paragraph_lines:
            flush(line_number - 1)
        if not paragraph_lines:
            paragraph_heading = heading
            paragraph_page = page
            paragraph_start_line = line_number
        paragraph_lines.append(raw_line)
    flush(len(lines))

    passages: List[Dict[str, Any]] = []
    for paragraph_number, (section, page_number, start_line, end_line, paragraph) in enumerate(paragraphs):
        passage_id = "fb_para_" + stable_hash(
            f"{doc_uid}\n{paragraph_number}\n{section}\n{page_number}\n{paragraph}", 18
        )
        year_list = [doc_period] if doc_period is not None else []
        passage_text = "\n".join(
            [
                f"COMPANY: {company}",
                f"DOCUMENT: {normalize_space(query.get('doc_name'))}",
                f"DOCUMENT_PERIOD: {normalize_space(query.get('doc_period'))}",
                f"SECTION: {section}",
                f"PAGE: {page_number if page_number is not None else ''}",
                f"SOURCE_PARAGRAPH_LINES: {start_line}-{end_line}",
                "ORIGINAL_PARAGRAPH:",
                paragraph,
            ]
        )
        passages.append(
            {
                "passage_id": passage_id,
                "passage_type": "financial_narrative_paragraph",
                "doc_id": doc_uid,
                "source_doc_name": company,
                "source_doc_names": [company],
                "source_file": source_file,
                "entity_type": "company",
                "title": section,
                "text": passage_text,
                "paragraph_text": paragraph,
                "company": [company],
                "year": year_list,
                "reporting_years": year_list,
                "metric": section,
                "metrics": [section],
                "association_kind": "aspect",
                "association_names": [section],
                "metric_hierarchy": [],
                "metric_row_label": section,
                "metric_search_label": section,
                "original_table_header_context": "",
                "original_metric_row_text": paragraph,
                "unit": "",
                "scale": "",
                "unit_scale_note": "",
                "page": page_number,
                "paragraph_start_line": start_line,
                "paragraph_end_line": end_line,
                "source_query_indices": [0],
                "source_row_indices": [row_index],
                "financebench_natural_paragraph": True,
            }
        )
    return passages


def clean_aliases(values: Any, company: str) -> List[str]:
    if isinstance(values, str):
        values = [values]
    if not isinstance(values, list):
        values = []
    output = [company] if company else []
    seen = {normalize_key(company)} if company else set()
    for value in values:
        name = normalize_space(value)
        key = normalize_key(name)
        if not name or not key or key == normalize_key(SENTINEL_DOC_NAME) or key in seen:
            continue
        seen.add(key)
        output.append(name)
    return output


def adapt_passages_and_query_map(
    *,
    query_dir: Path,
    query: Dict[str, Any],
    source_markdown: str,
    source_file: str,
    include_paragraphs: bool,
) -> Tuple[int, int]:
    passages_path = query_dir / "passages.jsonl"
    query_map_path = query_dir / "query_passage_map.jsonl"
    passages = read_jsonl(passages_path) if passages_path.exists() else []
    company = normalize_space(query.get("company")) or normalize_space(query.get("doc_name"))
    pages = page_by_line(source_markdown)

    for passage in passages:
        passage["source_doc_name"] = company
        passage["source_doc_names"] = [company]
        passage["company"] = clean_aliases(passage.get("company"), company)
        passage["doc_id"] = normalize_space(query.get("doc_uid")) or passage.get("doc_id")
        passage["source_file"] = source_file
        passage["financebench_id"] = query.get("financebench_id")
        passage["financebench_row_index"] = query.get("row_index")
        passage["doc_name"] = query.get("doc_name")
        passage["doc_type"] = query.get("doc_type")
        passage["doc_period"] = query.get("doc_period")
        passage["question_type"] = query.get("question_type")
        passage["question_reasoning"] = query.get("question_reasoning")
        passage_text = str(passage.get("text", ""))
        passage_text = passage_text.replace(
            f"ENTITY: {SENTINEL_DOC_NAME}", f"ENTITY: {company}"
        ).replace(
            f"SOURCE_FILE: {SENTINEL_DOC_NAME}.md", f"SOURCE_FILE: {source_file}"
        )
        passage["text"] = passage_text
        passage["page_start"] = page_for_global_line(pages, passage.get("table_start_line"))
        passage["page_end"] = page_for_global_line(pages, passage.get("table_end_line"))
        passage["page"] = page_for_global_line(
            pages, passage.get("row_start_line") or passage.get("table_start_line")
        )

    table_count = len(passages)
    paragraphs: List[Dict[str, Any]] = []
    if include_paragraphs:
        paragraphs = build_paragraph_passages(
            markdown=source_markdown,
            query=query,
            source_file=source_file,
            table_passages=passages,
        )
        passages.extend(paragraphs)
    write_jsonl(passages_path, passages)

    query_maps = read_jsonl(query_map_path)
    if not query_maps:
        raise RuntimeError(f"Loong passage builder did not produce {query_map_path}")
    qmap = query_maps[0]
    qmap.update(
        {
            "query_id": query.get("financebench_id"),
            "question_id": query.get("financebench_id"),
            "global_query_index": query.get("row_index"),
            "source_row_index": query.get("row_index"),
            "question": normalize_space(query.get("question")),
            "instruction": financebench_instruction(query),
            "answer": normalize_space(query.get("answer")),
            "docs": [company],
            "financebench_id": query.get("financebench_id"),
            "company": company,
            "doc_uid": query.get("doc_uid"),
            "doc_name": query.get("doc_name"),
            "doc_type": query.get("doc_type"),
            "doc_period": query.get("doc_period"),
            "question_type": query.get("question_type"),
            "question_reasoning": query.get("question_reasoning"),
        }
    )
    write_jsonl(query_map_path, [qmap])

    doc_metadata_path = query_dir / "doc_metadata.jsonl"
    if doc_metadata_path.exists():
        doc_rows = read_jsonl(doc_metadata_path)
        for row in doc_rows:
            row["source_doc_name"] = company
            row["source_doc_names"] = [company]
            row["source_file"] = source_file
            row["company"] = clean_aliases(row.get("company"), company)
            row["doc_id"] = normalize_space(query.get("doc_uid")) or row.get("doc_id")
            row["financebench_id"] = query.get("financebench_id")
            row["financebench_row_index"] = query.get("row_index")
        write_jsonl(doc_metadata_path, doc_rows)
    return table_count, len(paragraphs)


PARAGRAPH_RECORD_SYSTEM = """You extract EnSI retrieval records from one paragraph of a financial filing.

Return JSON only. Extract only information explicitly supported by the paragraph.
Use exactly these association kinds: property, relation, aspect.
- property: an attribute, value, policy, date, amount, or factual characteristic of the company.
- relation: a relationship between the company and another entity, segment, product, market, risk, contract, or event.
- aspect: a topic or perspective useful for retrieving the paragraph when no concise property/relation is better.
Do not answer any benchmark question. Do not use outside knowledge.
"""


def paragraph_record_prompt(passage: Dict[str, Any], max_records: int) -> str:
    return f"""Fixed company/entity: {normalize_space((passage.get('company') or [''])[0])}
Document: {normalize_space(passage.get('doc_name') or passage.get('source_file'))}
Section: {normalize_space(passage.get('title'))}

Extract at most {max_records} concise records from this single paragraph.

Return exactly:
{{
  "records": [
    {{
      "association_kind": "property|relation|aspect",
      "association_name": "short searchable name",
      "association_value": "concise grounded value or description"
    }}
  ]
}}

Paragraph:
{passage.get('paragraph_text') or passage.get('original_metric_row_text') or passage.get('text')}
"""


def build_paragraph_structured_records(
    *,
    records_path: Path,
    index_path: Path,
    passages_path: Path,
    record_module: Any,
    qa_module: Any,
    args: argparse.Namespace,
) -> Dict[str, int]:
    existing_records = read_jsonl(records_path)
    passages = read_jsonl(passages_path)
    paragraph_passages = [
        passage
        for passage in passages
        if passage.get("passage_type") == "financial_narrative_paragraph"
    ]
    # Table and other Loong records remain byte-for-byte in the original schema.
    records = [
        record
        for record in existing_records
        if record.get("passage_type") != "financial_narrative_paragraph"
    ]

    llm: Optional[Any] = None
    if not args.no_llm_paragraph_records and paragraph_passages:
        llm = qa_module.LLMClient(
            base_url=args.base_url,
            api_key=args.api_key,
            model=args.preprocessing_model or args.llm_model,
            temperature=args.preprocessing_temperature,
            retries=args.retries,
            sleep_seconds=args.sleep_seconds,
            disable_thinking=args.disable_thinking,
        )

    # Concurrent LLM extraction: paragraph passages are independent, so their
    # extraction calls run in a thread pool. Results are consumed in the
    # original passage order below, keeping records deterministic.
    llm_raw: Dict[int, Tuple[str, str]] = {}
    if llm is not None and paragraph_passages:
        def _extract_paragraph(indexed: Tuple[int, Dict[str, Any]]) -> Tuple[int, str, str]:
            idx, passage = indexed
            try:
                raw = llm.chat(
                    PARAGRAPH_RECORD_SYSTEM,
                    paragraph_record_prompt(passage, args.max_records_per_paragraph),
                    max_tokens=args.max_tokens_paragraph_records,
                )
                return idx, raw, ""
            except Exception as exc:
                return idx, "", str(exc)

        workers = max(1, int(getattr(args, "paragraph_workers", 16) or 16))
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for idx, raw, err in tqdm(
                pool.map(_extract_paragraph, enumerate(paragraph_passages)),
                total=len(paragraph_passages),
                desc="Extracting paragraph records",
                unit="paragraph",
            ):
                llm_raw[idx] = (raw, err)

    errors = 0
    created = 0
    for passage_index, passage in enumerate(paragraph_passages):
        companies = record_module.clean_company_list(passage.get("company", []))
        if not companies:
            fallback_company = normalize_space(passage.get("source_doc_name"))
            companies = [fallback_company] if fallback_company else []
        if not companies:
            errors += 1
            continue
        years = record_module.reporting_years_for_passage(passage)
        year = years[0] if years else (parse_fiscal_year(passage.get("doc_period")) or -1)
        entity_aliases = (
            record_module.build_entity_aliases(year, companies) if year >= 1900 else companies
        )
        entity = entity_aliases[0] if entity_aliases else companies[0]
        section = normalize_space(passage.get("title")) or "filing content"
        paragraph = normalize_space(
            passage.get("paragraph_text") or passage.get("original_metric_row_text")
        )

        specs: List[Dict[str, Any]] = []
        extraction_error = ""
        if llm is not None:
            raw, extraction_error = llm_raw.get(passage_index, ("", "missing extraction result"))
            if extraction_error:
                errors += 1
            else:
                try:
                    obj = qa_module.safe_json_loads(raw)
                    raw_specs = obj.get("records", []) if isinstance(obj, dict) else []
                    if isinstance(raw_specs, list):
                        specs = [spec for spec in raw_specs if isinstance(spec, dict)]
                except Exception as exc:
                    extraction_error = str(exc)
                    errors += 1

        if not specs:
            specs = [
                {
                    "association_kind": "aspect",
                    "association_name": section,
                    "association_value": "",
                }
            ]

        seen = set()
        for local_index, spec in enumerate(specs[: args.max_records_per_paragraph]):
            kind = normalize_space(spec.get("association_kind")).lower()
            if kind not in {"property", "relation", "aspect"}:
                kind = "aspect"
            name = normalize_space(spec.get("association_name"))[:240] or section
            value = normalize_space(spec.get("association_value"))[:1800]
            key = (kind, normalize_key(name), normalize_key(value))
            if not key[1] or key in seen:
                continue
            seen.add(key)
            record = record_module.make_record(
                passage,
                entity=entity,
                entity_aliases=entity_aliases,
                association_kind=kind,
                association_name=name,
                association_value=value,
                year=year,
                company_aliases=companies,
                metric=name,
            )
            record["record_id"] = "finrec_" + stable_hash(
                f"{passage.get('passage_id')}\n{kind}\n{name}\n{value}\n{local_index}", 16
            )
            record["financial_search_text"] = " | ".join(
                item for item in [name, value, section, paragraph] if item
            )
            record["values_in_index"] = bool(value)
            record["financebench_natural_paragraph"] = True
            record["paragraph_record_source"] = "llm" if llm is not None and not extraction_error else "fallback"
            if extraction_error:
                record["paragraph_record_error"] = extraction_error
            records.append(record)
            created += 1

    index: Dict[str, List[str]] = {}
    for record in records:
        index.setdefault(str(record.get("index_key", "")), []).append(str(record.get("record_id", "")))
    write_jsonl(records_path, records)
    compatibility_path = records_path.parent / "financial_records.jsonl"
    write_jsonl(compatibility_path, records)
    write_json(index_path, index)
    stats = {
        "num_paragraph_passages": len(paragraph_passages),
        "num_paragraph_records": created,
        "num_paragraph_record_errors": errors,
    }
    metadata_path = records_path.parent / "metadata.json"
    metadata: Dict[str, Any] = {}
    if metadata_path.exists():
        try:
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        except Exception:
            metadata = {}
    metadata.update(
        {
            "num_records": len(records),
            "paragraph_passage_definition": "one natural paragraph outside tables per passage",
            "paragraph_record_schema": "property|relation|aspect",
            "paragraph_records_use_llm": not args.no_llm_paragraph_records,
            **stats,
        }
    )
    write_json(metadata_path, metadata)
    return stats


def materialize_private_source(markdown_path: Path, query_dir: Path) -> Path:
    source_dir = query_dir / "source_doc"
    source_dir.mkdir(parents=True, exist_ok=True)
    target = source_dir / f"{SENTINEL_DOC_NAME}.md"
    shutil.copy2(markdown_path, target)
    return target


JUSTIFICATION_SYSTEM = """You write the final justification for a FinanceBench prediction.

The final answer is fixed and must not be changed. Write the justification in English only. Use only the supplied retrieval plan and retrieved filing evidence. Explain concisely why the fixed answer follows from the evidence. If calculation is involved, show the inputs, operation, and rounding. Preserve fiscal period, currency, sign, percentage, per-share status, and table scale. Do not mention the gold answer, gold justification, benchmark labels, or outside knowledge.

Return JSON only:
{
  "justification": "grounded explanation",
  "used_passage_ids": ["passage id"]
}
"""


def generate_prediction_justification(
    *,
    qa_module: Any,
    query: Dict[str, Any],
    prediction: str,
    trace: Dict[str, Any],
    args: argparse.Namespace,
) -> Dict[str, Any]:
    llm = qa_module.LLMClient(
        base_url=args.base_url,
        api_key=args.api_key,
        model=args.justification_model or args.llm_model,
        temperature=args.justification_temperature,
        retries=args.retries,
        sleep_seconds=args.sleep_seconds,
        disable_thinking=args.disable_thinking,
    )
    plan = trace.get("plan", {})
    record_evidence = str(trace.get("record_evidence", ""))[:18000]
    passage_evidence = str(trace.get("passage_evidence", ""))[:36000]
    retrieved = trace.get("retrieved", [])
    available_ids = [
        normalize_space(item.get("passage_id"))
        for item in retrieved
        if isinstance(item, dict) and normalize_space(item.get("passage_id"))
    ]
    prompt = f"""Question:
{query.get('question', '')}

Fixed final answer (do not revise):
{prediction}

Retrieval/calculation plan:
{json.dumps(plan, ensure_ascii=False, indent=2)}

Retrieved record evidence:
{record_evidence}

Retrieved original passage evidence:
{passage_evidence}

Available passage ids:
{json.dumps(available_ids, ensure_ascii=False)}
"""
    raw = llm.chat(JUSTIFICATION_SYSTEM, prompt, max_tokens=args.max_tokens_justification)
    try:
        obj = qa_module.safe_json_loads(raw)
    except Exception:
        obj = {}
    if not isinstance(obj, dict):
        obj = {}
    justification = normalize_space(obj.get("justification"))
    used_ids = obj.get("used_passage_ids", [])
    if isinstance(used_ids, str):
        used_ids = [used_ids]
    if not isinstance(used_ids, list):
        used_ids = []
    allowed_id_set = set(available_ids)
    clean_used_ids: List[str] = []
    for value in used_ids:
        passage_id = normalize_space(value)
        if passage_id and passage_id in allowed_id_set and passage_id not in clean_used_ids:
            clean_used_ids.append(passage_id)
    if not justification:
        evidence_fallback = normalize_space(passage_evidence)[:2400]
        justification = (
            f"Supporting retrieved filing evidence: {evidence_fallback}"
            if evidence_fallback
            else "No grounded justification was returned from the retrieved evidence."
        )
    if not clean_used_ids:
        clean_used_ids = available_ids[:5]
    return {
        "justification": justification,
        "used_passage_ids": clean_used_ids,
        "raw_response": raw,
    }


def query_dir_name(query: Dict[str, Any], fallback_index: int) -> str:
    row_index = query.get("row_index", fallback_index)
    try:
        row_prefix = f"{int(row_index):05d}"
    except Exception:
        row_prefix = f"{fallback_index:05d}"
    qid = safe_filename(query.get("financebench_id") or f"query_{fallback_index}", 70)
    return f"query_{row_prefix}_{qid}"


DOCUMENT_CACHE_VERSION = 1


def document_cache_name(query: Dict[str, Any]) -> str:
    doc_uid = normalize_space(query.get("doc_uid")) or financebench_doc_uid(query)
    return f"{safe_filename(doc_uid, 150)}__{stable_hash(doc_uid, 10)}"


def document_preprocess_signature(
    markdown_path: Path,
    query: Dict[str, Any],
    args: argparse.Namespace,
) -> Tuple[str, Dict[str, Any]]:
    stat = markdown_path.stat()
    config = {
        "cache_version": DOCUMENT_CACHE_VERSION,
        "doc_uid": normalize_space(query.get("doc_uid")) or financebench_doc_uid(query),
        "source_file": markdown_path.name,
        "source_size": stat.st_size,
        "source_mtime_ns": stat.st_mtime_ns,
        "include_paragraphs": not args.no_paragraph_passages,
        "llm_table_extraction": not args.no_llm_table_extraction,
        "llm_paragraph_records": not args.no_llm_paragraph_records,
        "llm_model": args.preprocessing_model or args.llm_model,
        "chunk_lines": args.chunk_lines,
        "overlap_lines": args.overlap_lines,
        "max_records_per_paragraph": args.max_records_per_paragraph,
        "max_tokens_paragraph_records": args.max_tokens_paragraph_records,
    }
    serialized = json.dumps(config, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest(), config


def document_cache_ready(cache_dir: Path, signature: str) -> bool:
    state_path = cache_dir / "document_state.json"
    required = [
        cache_dir / "passages.jsonl",
        cache_dir / "records" / "records.jsonl",
        cache_dir / "records" / "index.json",
    ]
    if not state_path.is_file() or not all(path.is_file() for path in required):
        return False
    try:
        state = json.loads(state_path.read_text(encoding="utf-8"))
    except Exception:
        return False
    return state.get("status") == "ready" and state.get("preprocess_signature") == signature


def write_query_map_for_cached_document(
    *,
    query_dir: Path,
    query: Dict[str, Any],
) -> Path:
    company = normalize_space(query.get("company")) or normalize_space(query.get("doc_name"))
    qid = normalize_space(query.get("financebench_id"))
    qmap = {
        "query_index": 0,
        "selected_query_index": 0,
        "global_query_index": query.get("row_index"),
        "financial_query_index": 0,
        "source_row_index": query.get("row_index"),
        "question_id": qid,
        "query_id": qid,
        "question": normalize_space(query.get("question")),
        "instruction": financebench_instruction(query),
        # Online QA must not see the gold answer. Official scoring reads it only
        # from predictions.jsonl after all selected predictions are complete.
        "answer": "",
        "docs": [company],
        "financebench_id": qid,
        "company": company,
        "doc_uid": query.get("doc_uid"),
        "doc_name": query.get("doc_name"),
        "doc_type": query.get("doc_type"),
        "doc_period": query.get("doc_period"),
        "question_type": query.get("question_type"),
        "question_reasoning": query.get("question_reasoning"),
    }
    path = query_dir / "query_passage_map.jsonl"
    write_jsonl(path, [qmap])
    return path


def sanitize_document_cache_metadata(cache_dir: Path) -> None:
    """Remove first-query metadata from artifacts that are shared by a document."""
    query_only_keys = {
        "financebench_id",
        "financebench_row_index",
        "question_type",
        "question_reasoning",
    }
    passages_path = cache_dir / "passages.jsonl"
    passages = read_jsonl(passages_path)
    for passage in passages:
        for key in query_only_keys:
            passage.pop(key, None)
    write_jsonl(passages_path, passages)

    doc_metadata_path = cache_dir / "doc_metadata.jsonl"
    if doc_metadata_path.is_file():
        rows = read_jsonl(doc_metadata_path)
        for row in rows:
            for key in query_only_keys:
                row.pop(key, None)
        write_jsonl(doc_metadata_path, rows)


def import_legacy_query_cache(
    *,
    legacy_query_dir: Path,
    document_cache_dir: Path,
    query: Dict[str, Any],
    markdown_path: Path,
    preprocess_signature: str,
    preprocess_config: Dict[str, Any],
) -> Optional[Dict[str, Any]]:
    """Promote one old per-query corpus into the reusable document cache."""
    legacy_state_path = legacy_query_dir / "pipeline_state.json"
    if legacy_state_path.is_file():
        try:
            legacy_state = json.loads(legacy_state_path.read_text(encoding="utf-8"))
            legacy_doc_uid = normalize_space(legacy_state.get("doc_uid"))
            current_doc_uid = normalize_space(query.get("doc_uid")) or financebench_doc_uid(query)
            if legacy_doc_uid and legacy_doc_uid != current_doc_uid:
                return None
        except Exception:
            pass

    required = [
        legacy_query_dir / "passages.jsonl",
        legacy_query_dir / "records" / "records.jsonl",
        legacy_query_dir / "records" / "index.json",
    ]
    if not all(path.is_file() for path in required):
        raise FileNotFoundError(
            "Legacy query directory does not contain passages.jsonl, "
            "records/records.jsonl, and records/index.json: "
            f"{legacy_query_dir}"
        )

    if document_cache_dir.exists():
        shutil.rmtree(document_cache_dir)
    document_cache_dir.mkdir(parents=True, exist_ok=True)
    for filename in ["passages.jsonl", "doc_metadata.jsonl"]:
        source = legacy_query_dir / filename
        if source.is_file():
            shutil.copy2(source, document_cache_dir / filename)
    shutil.copytree(legacy_query_dir / "records", document_cache_dir / "records")
    legacy_source = legacy_query_dir / "source_doc"
    if legacy_source.is_dir():
        shutil.copytree(legacy_source, document_cache_dir / "source_doc")
    sanitize_document_cache_metadata(document_cache_dir)

    passages = read_jsonl(document_cache_dir / "passages.jsonl")
    records = read_jsonl(document_cache_dir / "records" / "records.jsonl")
    table_count = sum(1 for row in passages if row.get("passage_type") == "financial_metric_row")
    paragraph_count = sum(
        1 for row in passages if row.get("passage_type") == "financial_narrative_paragraph"
    )
    paragraph_records = sum(
        1 for row in records if row.get("passage_type") == "financial_narrative_paragraph"
    )
    state = {
        "status": "ready",
        "cache_version": DOCUMENT_CACHE_VERSION,
        "cache_imported_from": str(legacy_query_dir),
        "doc_uid": query.get("doc_uid"),
        "doc_name": query.get("doc_name"),
        "company": query.get("company"),
        "source_markdown": str(markdown_path),
        "preprocess_signature": preprocess_signature,
        "preprocess_config": preprocess_config,
        "passages_path": str(document_cache_dir / "passages.jsonl"),
        "records_path": str(document_cache_dir / "records" / "records.jsonl"),
        "index_path": str(document_cache_dir / "records" / "index.json"),
        "num_table_passages": table_count,
        "num_paragraph_passages": paragraph_count,
        "num_paragraph_records": paragraph_records,
        "num_paragraph_record_errors": 0,
        "num_records": len(records),
    }
    write_json(document_cache_dir / "document_state.json", state)
    return state


def completed_query(query_dir: Path, skip_qa: bool) -> bool:
    state_path = query_dir / "pipeline_state.json"
    if not state_path.exists():
        return False
    state = json.loads(state_path.read_text(encoding="utf-8"))
    expected = "preprocessed" if skip_qa else "finished"
    return state.get("status") == expected


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="FinanceBench query-isolated adapter that executes the Loong Financial V3 logic."
    )
    parser.add_argument(
        "--data_dir",
        default="data",
        help="Local FinanceBench filing directory; full Markdown filings are read from <data_dir>/md.",
    )
    parser.add_argument(
        "--query_manifest",
        default=None,
        help="Optional local manifest override. By default query rows are streamed from Hugging Face.",
    )
    parser.add_argument("--hf_dataset", default="PatronusAI/financebench")
    parser.add_argument("--hf_config", default="default")
    parser.add_argument("--hf_split", default="train")
    parser.add_argument("--hf_token", default=os.environ.get("HF_TOKEN", ""))
    parser.add_argument("--work_dir", default="data/financebench_query_isolated_v3")
    parser.add_argument(
        "--document_cache_dir",
        default=None,
        help="Shared preprocessed-document cache. Defaults to <work_dir>/document_cache.",
    )
    parser.add_argument("--loong_scripts_dir", default=None)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--global_start", type=int, default=None, help=argparse.SUPPRESS)
    parser.add_argument("--limit", type=int, default=5)
    parser.add_argument("--skip_completed_queries", action="store_true")
    parser.add_argument("--rebuild_query_dirs", action="store_true")
    parser.add_argument(
        "--rebuild_document_cache",
        action="store_true",
        help="Delete and rebuild the shared document cache before processing queries.",
    )
    parser.add_argument(
        "--seed_document_cache_from_query_dir",
        default=None,
        help=(
            "Optional old per-query directory to promote into the matching shared document cache. "
            "Its passages/records/index are reused without preprocessing."
        ),
    )
    parser.add_argument("--stop_on_error", action="store_true")
    parser.add_argument("--skip_qa", action="store_true", help="Build private corpora and indexes only.")

    parser.add_argument("--base_url", default="https://api.openai.com/v1")
    parser.add_argument("--api_key", default=os.environ.get("OPENAI_API_KEY", ""))
    parser.add_argument("--llm_model", default="gpt-4.1")
    parser.add_argument(
        "--preprocessing_model",
        default=None,
        help="Optional model for table/alias/paragraph-record preprocessing.",
    )
    parser.add_argument(
        "--justification_model",
        default=None,
        help="Optional model for the evidence-grounded prediction justification.",
    )
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--preprocessing_temperature", type=float, default=0.0)
    parser.add_argument("--justification_temperature", type=float, default=0.0)
    parser.add_argument("--max_tokens_alias", type=int, default=1024)
    parser.add_argument("--max_tokens_tables", type=int, default=4096)
    parser.add_argument("--max_tokens_plan", type=int, default=2048)
    parser.add_argument("--max_tokens_answer", type=int, default=2048)
    parser.add_argument("--max_tokens_justification", type=int, default=1600)
    parser.add_argument("--retries", type=int, default=3)
    parser.add_argument("--sleep_seconds", type=float, default=2.0)
    parser.add_argument("--disable_thinking", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--no_llm_table_extraction", action="store_true")
    parser.add_argument("--chunk_lines", type=int, default=260)
    parser.add_argument("--overlap_lines", type=int, default=35)

    parser.add_argument(
        "--no_paragraph_passages",
        action="store_true",
        help="Disable natural-paragraph passages and keep only Loong table-row passages.",
    )
    parser.add_argument(
        "--no_llm_paragraph_records",
        action="store_true",
        help="Use one fallback aspect per paragraph instead of LLM property/relation/aspect extraction.",
    )
    parser.add_argument("--max_records_per_paragraph", type=int, default=8)
    parser.add_argument("--max_tokens_paragraph_records", type=int, default=1200)
    parser.add_argument("--paragraph_workers", type=int, default=16)

    parser.add_argument("--embedding_model_path", default="")
    parser.add_argument("--embedding_batch_size", type=int, default=64)
    parser.add_argument("--no_embeddings", action="store_true")
    parser.add_argument("--disable_planner", action="store_true")
    parser.add_argument("--top_k", type=int, default=12)

    # Evaluation is intentionally unavailable in the QA command. Step 03 owns
    # all scoring after the selected prediction set is complete.
    return parser


def main() -> None:
    args = build_parser().parse_args()
    display_start = args.global_start if args.global_start is not None else args.start
    if args.limit is not None and args.limit <= 0:
        raise ValueError("--limit must be > 0")
    if args.max_records_per_paragraph <= 0:
        raise ValueError("--max_records_per_paragraph must be > 0")
    if args.max_tokens_paragraph_records <= 0:
        raise ValueError("--max_tokens_paragraph_records must be > 0")
    if args.max_tokens_justification <= 0:
        raise ValueError("--max_tokens_justification must be > 0")

    data_dir = Path(args.data_dir).expanduser().resolve()
    work_dir = Path(args.work_dir).expanduser().resolve()
    document_cache_root = (
        Path(args.document_cache_dir).expanduser().resolve()
        if args.document_cache_dir
        else work_dir / "document_cache"
    )
    scripts_dir = discover_loong_scripts_dir(args.loong_scripts_dir)
    passage_module, record_module, qa_module = load_loong_modules(scripts_dir)
    query_manifest: Optional[Path] = None
    if args.query_manifest:
        query_manifest = Path(args.query_manifest).expanduser().resolve()
        if not query_manifest.is_file():
            raise FileNotFoundError(f"Missing FinanceBench query manifest: {query_manifest}")
        queries = select_queries(query_manifest, args.start, args.limit)
        query_source = f"local_manifest:{query_manifest}"
    else:
        queries, online_method = load_huggingface_queries(
            dataset_name=args.hf_dataset,
            config=args.hf_config,
            split=args.hf_split,
            start=args.start,
            limit=args.limit,
            token=args.hf_token,
        )
        query_source = (
            f"https://huggingface.co/datasets/{args.hf_dataset} "
            f"config={args.hf_config} split={args.hf_split} method={online_method}"
        )
    docs_by_uid = doc_manifest_index(data_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    if args.rebuild_document_cache and document_cache_root.exists():
        shutil.rmtree(document_cache_root)
    document_cache_root.mkdir(parents=True, exist_ok=True)
    legacy_seed_dir = (
        Path(args.seed_document_cache_from_query_dir).expanduser().resolve()
        if args.seed_document_cache_from_query_dir
        else None
    )
    if legacy_seed_dir is not None and not legacy_seed_dir.is_dir():
        raise FileNotFoundError(f"Missing legacy query directory: {legacy_seed_dir}")

    print("=" * 100)
    print("FinanceBench query-isolated V3 adapter")
    print(f"Queries: {len(queries)} | global_start={display_start} | limit={args.limit}")
    print(f"Data directory: {data_dir}")
    print(f"Query source: {query_source}")
    print(f"Work directory: {work_dir}")
    print(f"Shared document cache: {document_cache_root}")
    if legacy_seed_dir is not None:
        print(f"Legacy query cache seed: {legacy_seed_dir}")
    print(f"Loong V3 modules: {scripts_dir}")
    print("Reuse: one filing -> one persistent passages/records/embedding cache -> many query-specific QA runs")
    print("Corpus: one natural paragraph per passage + Loong financial-table row passages")
    print("Paragraph records: property/relation/aspect extraction")
    print("Gold leakage policy: answer/evidence/justification are never used to build or retrieve passages")
    print("=" * 100)

    aggregate: List[Dict[str, Any]] = []
    predictions: List[Dict[str, Any]] = []

    for ordinal, query in enumerate(queries, start=1):
        query_dir = work_dir / query_dir_name(query, display_start + ordinal - 1)
        qid = normalize_space(query.get("financebench_id")) or query_dir.name
        print("\n" + "-" * 100)
        print(f"[{ordinal}/{len(queries)}] {qid}: {normalize_space(query.get('question'))}")
        print(f"Private query directory: {query_dir}")

        if args.skip_completed_queries and completed_query(query_dir, args.skip_qa):
            state = json.loads((query_dir / "pipeline_state.json").read_text(encoding="utf-8"))
            state["status"] = "skipped_completed_query"
            aggregate.append(state)
            if state.get("prediction") is not None:
                predictions.append(state)
            print("Skipped completed query.")
            continue

        if args.rebuild_query_dirs and query_dir.exists():
            shutil.rmtree(query_dir)
        query_dir.mkdir(parents=True, exist_ok=True)

        try:
            markdown_path = resolve_markdown_path(query, data_dir, docs_by_uid)
            preprocess_signature, preprocess_config = document_preprocess_signature(
                markdown_path, query, args
            )
            document_cache_dir = document_cache_root / document_cache_name(query)
            cache_hit = document_cache_ready(document_cache_dir, preprocess_signature)

            if cache_hit:
                print(f"Document cache HIT: {document_cache_dir}")
                document_state = json.loads(
                    (document_cache_dir / "document_state.json").read_text(encoding="utf-8")
                )
            else:
                document_state = None
                if legacy_seed_dir is not None:
                    document_state = import_legacy_query_cache(
                        legacy_query_dir=legacy_seed_dir,
                        document_cache_dir=document_cache_dir,
                        query=query,
                        markdown_path=markdown_path,
                        preprocess_signature=preprocess_signature,
                        preprocess_config=preprocess_config,
                    )
                    if document_state is not None:
                        cache_hit = True
                        print(f"Document cache IMPORTED from legacy query: {legacy_seed_dir}")
                if document_state is None:
                    print(f"Document cache MISS: preprocessing {markdown_path.name}")
                    if document_cache_dir.exists():
                        shutil.rmtree(document_cache_dir)
                    document_cache_dir.mkdir(parents=True, exist_ok=True)
                    private_source = materialize_private_source(markdown_path, document_cache_dir)
                    markdown = markdown_path.read_text(encoding="utf-8", errors="ignore")

                    adapter_path = document_cache_dir / "financebench_loong_adapter.jsonl"
                    write_jsonl(adapter_path, [build_adapter_row(query)])

                    passage_module.build_loong_financial_passages(
                    loong_path=str(adapter_path),
                    doc_dir=str(private_source.parent),
                    output_dir=str(document_cache_dir),
                    start_financial_query=0,
                    limit_financial_queries=1,
                    base_url=args.base_url,
                    api_key=args.api_key,
                    llm_model=args.preprocessing_model or args.llm_model,
                    temperature=args.preprocessing_temperature,
                    max_tokens_alias=args.max_tokens_alias,
                    max_tokens_tables=args.max_tokens_tables,
                    retries=args.retries,
                    sleep_seconds=args.sleep_seconds,
                    disable_thinking=args.disable_thinking,
                    chunk_lines=args.chunk_lines,
                    overlap_lines=args.overlap_lines,
                    use_llm=not args.no_llm_table_extraction,
                    resume=False,
                    )

                    table_passages, paragraph_passages = adapt_passages_and_query_map(
                    query_dir=document_cache_dir,
                    query=query,
                    source_markdown=markdown,
                    source_file=markdown_path.name,
                    include_paragraphs=not args.no_paragraph_passages,
                    )
                    sanitize_document_cache_metadata(document_cache_dir)

                    passages_path = document_cache_dir / "passages.jsonl"
                    records_dir = document_cache_dir / "records"
                    records_path_string, index_path_string = record_module.build_financial_records(
                    passages_path=str(passages_path), output_dir=str(records_dir)
                    )
                    records_path = Path(records_path_string)
                    index_path = Path(index_path_string)
                    paragraph_record_stats = build_paragraph_structured_records(
                    records_path=records_path,
                    index_path=index_path,
                    passages_path=passages_path,
                    record_module=record_module,
                    qa_module=qa_module,
                    args=args,
                    )
                    num_records = len(read_jsonl(records_path))
                    if not args.no_embeddings:
                        qa_module.UnifiedRetriever(
                            str(records_path),
                            embedding_model_path=args.embedding_model_path,
                            embedding_batch_size=args.embedding_batch_size,
                            use_embeddings=True,
                            embedding_cache_path=str(
                                document_cache_dir / "embeddings" / "records.npy"
                            ),
                        )
                # These files are only temporary inputs for the Loong document
                # builder and may contain the first query/gold answer. They must
                # never become part of the reusable document cache.
                    adapter_path.unlink(missing_ok=True)
                    (document_cache_dir / "query_passage_map.jsonl").unlink(missing_ok=True)
                    document_state = {
                    "status": "ready",
                    "cache_version": DOCUMENT_CACHE_VERSION,
                    "doc_uid": query.get("doc_uid"),
                    "doc_name": query.get("doc_name"),
                    "company": query.get("company"),
                    "source_markdown": str(markdown_path),
                    "preprocess_signature": preprocess_signature,
                    "preprocess_config": preprocess_config,
                    "passages_path": str(passages_path),
                    "records_path": str(records_path),
                    "index_path": str(index_path),
                    "num_table_passages": table_passages,
                    "num_paragraph_passages": paragraph_passages,
                    **paragraph_record_stats,
                    "num_records": num_records,
                    }
                    write_json(document_cache_dir / "document_state.json", document_state)
                    print(f"Document cache READY: {document_cache_dir}")

            passages_path = document_cache_dir / "passages.jsonl"
            records_path = document_cache_dir / "records" / "records.jsonl"
            index_path = document_cache_dir / "records" / "index.json"
            embedding_cache_path = document_cache_dir / "embeddings" / "records.npy"
            table_passages = int(document_state.get("num_table_passages", 0))
            paragraph_passages = int(document_state.get("num_paragraph_passages", 0))
            paragraph_record_stats = {
                "num_paragraph_passages": int(document_state.get("num_paragraph_passages", 0)),
                "num_paragraph_records": int(document_state.get("num_paragraph_records", 0)),
                "num_paragraph_record_errors": int(document_state.get("num_paragraph_record_errors", 0)),
            }
            num_records = int(document_state.get("num_records", len(read_jsonl(records_path))))

            query_map_path = write_query_map_for_cached_document(
                query_dir=query_dir,
                query=query,
            )
            write_json(
                query_dir / "document_cache_ref.json",
                {
                    "doc_uid": query.get("doc_uid"),
                    "document_cache_dir": str(document_cache_dir),
                    "document_cache_hit": cache_hit,
                    "preprocess_signature": preprocess_signature,
                    "passages_path": str(passages_path),
                    "records_path": str(records_path),
                    "index_path": str(index_path),
                    "embedding_cache_path": str(embedding_cache_path),
                },
            )

            result_row: Dict[str, Any] = {
                "row_index": query.get("row_index"),
                "financebench_id": qid,
                "company": query.get("company"),
                "doc_uid": query.get("doc_uid"),
                "doc_name": query.get("doc_name"),
                "doc_type": query.get("doc_type"),
                "doc_period": query.get("doc_period"),
                "question_type": query.get("question_type"),
                "question_reasoning": query.get("question_reasoning"),
                "question": query.get("question"),
                "gold_answer": query.get("answer"),
                "gold_justification": query.get("justification"),
                "query_dir": str(query_dir),
                "document_cache_dir": str(document_cache_dir),
                "document_cache_hit": cache_hit,
                "source_markdown": str(markdown_path),
                "passages_path": str(passages_path),
                "records_path": str(records_path),
                "index_path": str(index_path),
                "embedding_cache_path": str(embedding_cache_path),
                "num_table_passages": table_passages,
                "num_paragraph_passages": paragraph_passages,
                **paragraph_record_stats,
                "num_records": num_records,
            }

            if args.skip_qa:
                result_row.update(
                    {
                        "status": "preprocessed",
                        "prediction": None,
                        "prediction_justification": None,
                        "used_passage_ids": [],
                    }
                )
            else:
                results_dir = query_dir / "results"
                qa_module.run_eval(
                    dataset_type="financial",
                    query_map_path=str(query_map_path),
                    records_path=str(records_path),
                    output_dir=str(results_dir),
                    start=0,
                    limit=1,
                    base_url=args.base_url,
                    api_key=args.api_key,
                    llm_model=args.llm_model,
                    temperature=args.temperature,
                    max_tokens_plan=args.max_tokens_plan,
                    max_tokens_answer=args.max_tokens_answer,
                    retries=args.retries,
                    sleep_seconds=args.sleep_seconds,
                    disable_thinking=args.disable_thinking,
                    embedding_model_path=args.embedding_model_path,
                    embedding_batch_size=args.embedding_batch_size,
                    no_embeddings=args.no_embeddings,
                    disable_planner=args.disable_planner,
                    top_k=args.top_k,
                    skip_existing_results=False,
                    force_llm_answer=True,
                    embedding_cache_path=str(embedding_cache_path),
                )
                qa_row = first_jsonl(results_dir / "summary.jsonl")
                prediction = qa_row.get("final_answer", "")
                trace_path_value = qa_row.get("trace_path")
                trace_path = Path(trace_path_value) if trace_path_value else results_dir / "query_00000_trace.json"
                if not trace_path.is_file():
                    raise FileNotFoundError(f"Missing QA trace required for justification: {trace_path}")
                trace = json.loads(trace_path.read_text(encoding="utf-8"))
                justification_result = generate_prediction_justification(
                    qa_module=qa_module,
                    query=query,
                    prediction=normalize_space(prediction),
                    trace=trace,
                    args=args,
                )
                prediction_justification = justification_result["justification"]
                used_passage_ids = justification_result["used_passage_ids"]
                result_row.update(
                    {
                        "status": "finished",
                        "prediction": prediction,
                        "prediction_justification": prediction_justification,
                        "used_passage_ids": used_passage_ids,
                        "prediction_raw": qa_row.get("final_answer_raw"),
                        "num_retrieved": qa_row.get("num_retrieved", 0),
                        "trace_path": str(trace_path),
                    }
                )
                final_output = {
                    "row_index": query.get("row_index"),
                    "financebench_id": qid,
                    "question": query.get("question"),
                    "answer": prediction,
                    "justification": prediction_justification,
                    "used_passage_ids": used_passage_ids,
                }
                write_json(results_dir / "final_output.json", final_output)
                write_json(results_dir / "justification_generation.json", justification_result)
            write_json(query_dir / "pipeline_state.json", result_row)
        except Exception as exc:
            result_row = {
                "row_index": query.get("row_index"),
                "financebench_id": qid,
                "question": query.get("question"),
                "gold_answer": query.get("answer"),
                "gold_justification": query.get("justification"),
                "status": "failed",
                "query_dir": str(query_dir),
                "error": str(exc),
                "traceback": traceback.format_exc(),
            }
            write_json(query_dir / "pipeline_error.json", result_row)
            write_json(query_dir / "pipeline_state.json", result_row)
            print(f"Query failed: {exc}")
            if args.stop_on_error:
                raise

        aggregate.append(result_row)
        if result_row.get("prediction") is not None:
            predictions.append(result_row)

    write_jsonl(work_dir / "summary.jsonl", aggregate)
    write_jsonl(work_dir / "predictions.jsonl", predictions)
    finished = [row for row in aggregate if row.get("status") in {"finished", "preprocessed"}]
    summary = {
        "architecture": "financebench-query-isolated-loong-v3-adapter",
        "data_dir": str(data_dir),
        "query_source": query_source,
        "query_manifest": str(query_manifest) if query_manifest else None,
        "hf_dataset": args.hf_dataset if not query_manifest else None,
        "hf_config": args.hf_config if not query_manifest else None,
        "hf_split": args.hf_split if not query_manifest else None,
        "work_dir": str(work_dir),
        "loong_scripts_dir": str(scripts_dir),
        "start": display_start,
        "limit": args.limit,
        "num_selected": len(aggregate),
        "num_finished": len(finished),
        "num_failed": sum(row.get("status") == "failed" for row in aggregate),
        "evaluation_status": "not_run; use 03_score_financebench.py after QA completes",
        "gold_leakage_policy": (
            "Gold answer/justification/evidence are excluded from corpus construction and retrieval; "
            "gold fields are read only after prediction for evaluation."
        ),
        "summary_jsonl": str(work_dir / "summary.jsonl"),
        "predictions_jsonl": str(work_dir / "predictions.jsonl"),
    }
    write_json(work_dir / "summary.json", summary)

    print("\n" + "=" * 100)
    print(f"Completed: {len(finished)}/{len(aggregate)} | failed: {summary['num_failed']}")
    print(f"Aggregate summary: {work_dir / 'summary.json'}")
    print(f"Predictions: {work_dir / 'predictions.jsonl'}")
    print("=" * 100)


if __name__ == "__main__":
    main()
