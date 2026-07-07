#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Build EnSI-RAG records for FinanceBench passages.

Design:
- entity = year + company name
- entity_type = company
- table rows get deterministic records from row label/header/value
- paragraphs get LLM-extracted aspect/property/relation/topic records
- all records keep doc_uid, so QA can filter to the single query document

Output:
  data/records/records.jsonl
  data/records/passage_embeddings.npy
  data/records/passage_embedding_meta.jsonl
  data/records/record_embeddings.npy
  data/records/record_embedding_meta.jsonl
"""

import argparse
import json
import re
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
from tqdm import tqdm

from fb_common import (
    Embedder,
    call_chat_completion,
    entity_name,
    extract_json_object,
    make_dir,
    normalize_space,
    read_jsonl,
    stable_hash,
    write_jsonl,
)


def nonempty(x: Any) -> bool:
    return bool(str(x or "").strip())


def clean_aspect(text: str) -> str:
    s = normalize_space(str(text or ""))
    s = re.sub(r"^[\-\*\d\.\)\s]+", "", s).strip()
    return s[:160]


def table_records_from_passage(p: Dict[str, Any]) -> List[Dict[str, Any]]:
    """
    Deterministically extract records from a table-row passage.
    Record aspect is the row label; value is tied to each header column when possible.
    """
    header = p.get("table_header") or []
    row = p.get("table_row_cells") or []
    if not isinstance(header, list):
        header = []
    if not isinstance(row, list):
        row = []

    row = [normalize_space(x) for x in row]
    header = [normalize_space(x) for x in header]

    records: List[Dict[str, Any]] = []
    if not row:
        return records

    # Usually first cell is metric/line item name.
    row_label = row[0] if row[0] else "table row"
    if not row_label or len(row_label) < 2:
        row_label = "table row"

    base_aspect = clean_aspect(row_label)

    # Add a general row-level record.
    records.append(
        {
            "aspect": base_aspect,
            "kind": "property",
            "value": " | ".join(row),
            "evidence_quote": p.get("raw_text") or " | ".join(row),
            "source": "deterministic_table_row",
        }
    )

    # Add column-specific records.
    # If header and row align, each non-label cell becomes a value record.
    n = min(len(header), len(row))
    for i in range(1, n):
        col = header[i] or f"column_{i}"
        val = row[i]
        if not val or val in {"-", "—", "–"}:
            continue
        records.append(
            {
                "aspect": base_aspect,
                "kind": "property",
                "value": f"{col}: {val}",
                "evidence_quote": f"{row_label} | {col} | {val}",
                "source": "deterministic_table_cell",
            }
        )

    # Also expose table title/header as topic records, useful for statement retrieval.
    table_title = normalize_space(p.get("table_title") or "")
    if table_title:
        records.append(
            {
                "aspect": table_title[:160],
                "kind": "topic",
                "value": base_aspect,
                "evidence_quote": table_title,
                "source": "deterministic_table_context",
            }
        )

    header_text = " | ".join(header)
    if header_text:
        records.append(
            {
                "aspect": "table header",
                "kind": "topic",
                "value": header_text[:300],
                "evidence_quote": header_text[:300],
                "source": "deterministic_table_context",
            }
        )

    return records


LLM_RECORD_SYSTEM = """You extract structured retrieval records from financial filings.
Return only valid JSON. Do not answer the question. Do not hallucinate.
Extract only facts explicitly supported by the passage.
"""

LLM_RECORD_PROMPT = """We are building an Entity-Structure-Indexed RAG index for FinanceBench.

Fixed entity:
- entity: "{entity}"
- entity_type: "company"

Given the passage below, extract useful records for retrieval and QA.

Allowed record kinds:
- "property": attributes, metrics, values, dates, amounts, financial facts
- "relation": relationships between the company and products, segments, subsidiaries, customers, risks, debts, contracts, etc.
- "topic": section-level topics, business activities, risks, accounting topics, policies, qualitative themes

Rules:
1. Only extract records grounded in the passage.
2. Do not invent values.
3. Prefer concise aspect names, e.g. "capital expenditures", "net sales", "dividends", "business segments", "risk factors", "long-term debt".
4. Keep evidence_quote short and copied from the passage.
5. For tables, extract row labels and values if present.
6. Return at most {max_records} records.

Output JSON:
{{
  "records": [
    {{
      "aspect": "short retrieval aspect",
      "kind": "property|relation|topic",
      "value": "value or short description",
      "evidence_quote": "minimal quote from passage"
    }}
  ]
}}

Passage:
\"\"\"
{passage_text}
\"\"\"
"""


def llm_records_from_passage(
    p: Dict[str, Any],
    base_url: str,
    api_key: str,
    model: str,
    temperature: float,
    max_tokens: int,
    max_records: int,
    retries: int,
    sleep_seconds: float,
    disable_thinking: bool,
) -> List[Dict[str, Any]]:
    prompt = LLM_RECORD_PROMPT.format(
        entity=p.get("entity") or entity_name(p.get("company"), p.get("doc_period")),
        max_records=max_records,
        passage_text=(p.get("text") or "")[:9000],
    )
    raw = call_chat_completion(
        prompt=prompt,
        system=LLM_RECORD_SYSTEM,
        base_url=base_url,
        api_key=api_key,
        model=model,
        temperature=temperature,
        max_tokens=max_tokens,
        retries=retries,
        sleep_seconds=sleep_seconds,
        disable_thinking=disable_thinking,
    )
    obj = extract_json_object(raw)
    if obj is None:
        return []

    if isinstance(obj, dict):
        recs = obj.get("records", [])
    elif isinstance(obj, list):
        recs = obj
    else:
        recs = []

    out: List[Dict[str, Any]] = []
    for r in recs:
        if not isinstance(r, dict):
            continue
        aspect = clean_aspect(r.get("aspect"))
        if not aspect:
            continue
        kind = str(r.get("kind") or "property").strip().lower()
        if kind not in {"property", "relation", "topic"}:
            kind = "property"
        value = normalize_space(r.get("value") or "")
        quote = normalize_space(r.get("evidence_quote") or "")
        out.append(
            {
                "aspect": aspect,
                "kind": kind,
                "value": value,
                "evidence_quote": quote,
                "source": "llm",
            }
        )
    return out[:max_records]


def cheap_paragraph_records(p: Dict[str, Any], max_records: int = 8) -> List[Dict[str, Any]]:
    """
    Fallback when --no_llm is used.
    This is lower quality but useful for debugging.
    """
    text = normalize_space(p.get("raw_text") or p.get("text") or "")
    records: List[Dict[str, Any]] = []

    keywords = [
        "revenue", "sales", "operating income", "net income", "cash flow",
        "capital expenditures", "property, plant and equipment", "dividend",
        "debt", "borrowings", "liquidity", "risk", "segment", "customer",
        "inventory", "gross margin", "tax", "acquisition", "impairment",
    ]
    lower = text.lower()
    for kw in keywords:
        if kw in lower:
            records.append(
                {
                    "aspect": kw,
                    "kind": "topic",
                    "value": text[:300],
                    "evidence_quote": text[:300],
                    "source": "cheap_keyword",
                }
            )
            if len(records) >= max_records:
                break

    if not records and text:
        records.append(
            {
                "aspect": "company filing information",
                "kind": "topic",
                "value": text[:300],
                "evidence_quote": text[:300],
                "source": "cheap_default",
            }
        )

    return records


def make_record(p: Dict[str, Any], r: Dict[str, Any], local_idx: int) -> Dict[str, Any]:
    ent = p.get("entity") or entity_name(p.get("company"), p.get("doc_period"))
    aspect = clean_aspect(r.get("aspect"))
    kind = str(r.get("kind") or "property").lower()
    value = normalize_space(r.get("value") or "")
    quote = normalize_space(r.get("evidence_quote") or "")
    record_id = "rec_" + stable_hash(
        "|".join(
            [
                str(p.get("passage_id")),
                ent,
                kind,
                aspect,
                value,
                str(local_idx),
            ]
        ),
        16,
    )

    record_text = (
        f"[Entity] {ent}\n"
        f"[Entity Type] company\n"
        f"[Kind] {kind}\n"
        f"[Aspect] {aspect}\n"
        f"[Value] {value}\n"
        f"[Company] {p.get('company')}\n"
        f"[Document] {p.get('doc_name')}\n"
        f"[Period] {p.get('doc_period')}\n"
        f"[Passage Type] {p.get('passage_type')}\n"
        f"[Evidence] {quote or (p.get('raw_text') or '')[:500]}"
    )

    return {
        "record_id": record_id,
        "passage_id": p.get("passage_id"),
        "doc_uid": p.get("doc_uid"),
        "doc_name": p.get("doc_name"),
        "company": p.get("company"),
        "doc_type": p.get("doc_type"),
        "doc_period": p.get("doc_period"),
        "gics_sector": p.get("gics_sector"),
        "page": p.get("page"),
        "passage_type": p.get("passage_type"),
        "entity": ent,
        "entity_type": "company",
        "kind": kind,
        "aspect": aspect,
        "value": value,
        "evidence_quote": quote,
        "source": r.get("source"),
        "record_text": record_text,
    }


def build_records(
    passages: List[Dict[str, Any]],
    use_llm: bool,
    llm_for_tables: bool,
    args: argparse.Namespace,
) -> List[Dict[str, Any]]:
    records: List[Dict[str, Any]] = []
    for p in tqdm(passages, desc="Building records"):
        ptype = p.get("passage_type")
        raw_recs: List[Dict[str, Any]] = []

        if ptype == "table_row":
            raw_recs.extend(table_records_from_passage(p))
            if use_llm and llm_for_tables:
                try:
                    raw_recs.extend(
                        llm_records_from_passage(
                            p=p,
                            base_url=args.base_url,
                            api_key=args.api_key,
                            model=args.llm_model,
                            temperature=args.temperature,
                            max_tokens=args.max_tokens_extract,
                            max_records=args.max_records_per_passage,
                            retries=args.retries,
                            sleep_seconds=args.sleep_seconds,
                            disable_thinking=args.disable_thinking,
                        )
                    )
                except Exception as e:
                    print(f"[WARN] LLM table extraction failed for {p.get('passage_id')}: {e}")
        else:
            if use_llm:
                try:
                    raw_recs.extend(
                        llm_records_from_passage(
                            p=p,
                            base_url=args.base_url,
                            api_key=args.api_key,
                            model=args.llm_model,
                            temperature=args.temperature,
                            max_tokens=args.max_tokens_extract,
                            max_records=args.max_records_per_passage,
                            retries=args.retries,
                            sleep_seconds=args.sleep_seconds,
                            disable_thinking=args.disable_thinking,
                        )
                    )
                except Exception as e:
                    print(f"[WARN] LLM paragraph extraction failed for {p.get('passage_id')}: {e}")
                    raw_recs.extend(cheap_paragraph_records(p, max_records=args.max_records_per_passage))
            else:
                raw_recs.extend(cheap_paragraph_records(p, max_records=args.max_records_per_passage))

        seen = set()
        for i, r in enumerate(raw_recs):
            key = (
                clean_aspect(r.get("aspect")).lower(),
                str(r.get("kind") or "").lower(),
                normalize_space(r.get("value")).lower(),
            )
            if key in seen or not key[0]:
                continue
            seen.add(key)
            records.append(make_record(p, r, local_idx=i))

    return records


def build_embeddings(
    passages: List[Dict[str, Any]],
    records: List[Dict[str, Any]],
    out_dir: Path,
    embedding_model_path: str,
    embedding_batch_size: int,
    embedding_device: str,
) -> None:
    embedder = Embedder(
        model_path=embedding_model_path,
        batch_size=embedding_batch_size,
        normalize_embeddings=True,
        device=embedding_device or None,
    )

    passage_texts = [p.get("text") or "" for p in passages]
    print(f"Embedding passages: {len(passage_texts)}")
    p_emb = embedder.encode(passage_texts)
    np.save(out_dir / "passage_embeddings.npy", p_emb)
    write_jsonl(
        out_dir / "passage_embedding_meta.jsonl",
        [
            {
                "passage_id": p.get("passage_id"),
                "doc_uid": p.get("doc_uid"),
                "company": p.get("company"),
                "doc_period": p.get("doc_period"),
                "passage_type": p.get("passage_type"),
            }
            for p in passages
        ],
    )

    record_texts = [r.get("record_text") or "" for r in records]
    print(f"Embedding records: {len(record_texts)}")
    r_emb = embedder.encode(record_texts)
    np.save(out_dir / "record_embeddings.npy", r_emb)
    write_jsonl(
        out_dir / "record_embedding_meta.jsonl",
        [
            {
                "record_id": r.get("record_id"),
                "passage_id": r.get("passage_id"),
                "doc_uid": r.get("doc_uid"),
                "company": r.get("company"),
                "doc_period": r.get("doc_period"),
                "passage_type": r.get("passage_type"),
                "aspect": r.get("aspect"),
                "kind": r.get("kind"),
            }
            for r in records
        ],
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", type=str, default="data")
    ap.add_argument("--passages_path", type=str, default=None)
    ap.add_argument("--out_dir", type=str, default=None)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--doc_uid", type=str, default=None)

    ap.add_argument("--no_llm", action="store_true")
    ap.add_argument("--llm_for_tables", action="store_true", help="By default table records are deterministic only.")
    ap.add_argument("--base_url", type=str, default="http://localhost:8000/v1")
    ap.add_argument("--api_key", type=str, default=os.environ.get("OPENAI_API_KEY", "EMPTY"))
    ap.add_argument("--llm_model", type=str, default="qwen3-32B")
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--max_tokens_extract", type=int, default=1200)
    ap.add_argument("--max_records_per_passage", type=int, default=10)
    ap.add_argument("--retries", type=int, default=3)
    ap.add_argument("--sleep_seconds", type=float, default=0.5)
    ap.add_argument("--disable_thinking", action="store_true")

    ap.add_argument("--skip_embeddings", action="store_true")
    ap.add_argument("--embedding_model_path", type=str, default="../../litsearch/qwen3-embedding-8B")
    ap.add_argument("--embedding_batch_size", type=int, default=16)
    ap.add_argument("--embedding_device", type=str, default=None)

    args = ap.parse_args()

    data_dir = Path(args.data_dir)
    passages_path = Path(args.passages_path) if args.passages_path else data_dir / "passages" / "passages.jsonl"
    out_dir = Path(args.out_dir) if args.out_dir else data_dir / "records"
    make_dir(out_dir)

    passages = read_jsonl(passages_path)
    if args.doc_uid:
        passages = [p for p in passages if p.get("doc_uid") == args.doc_uid]
    if args.start or args.limit is not None:
        end = None if args.limit is None else args.start + args.limit
        passages = passages[args.start:end]

    if not passages:
        raise RuntimeError(f"No passages loaded from {passages_path}")

    print(f"Loaded passages: {len(passages)}")
    records = build_records(
        passages=passages,
        use_llm=not args.no_llm,
        llm_for_tables=args.llm_for_tables,
        args=args,
    )

    records_path = out_dir / "records.jsonl"
    write_jsonl(records_path, records)
    print(f"Wrote records: {records_path} ({len(records)} records)")

    # Save filtered passages used for embedding/retrieval.
    used_passages_path = out_dir / "passages_used_for_records.jsonl"
    write_jsonl(used_passages_path, passages)

    if not args.skip_embeddings:
        build_embeddings(
            passages=passages,
            records=records,
            out_dir=out_dir,
            embedding_model_path=args.embedding_model_path,
            embedding_batch_size=args.embedding_batch_size,
            embedding_device=args.embedding_device,
        )

    print("Done.")


if __name__ == "__main__":
    main()
