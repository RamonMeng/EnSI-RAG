#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Build FinanceBench passages from Markdown converted PDFs.

Passage policy:
- paragraph: one natural paragraph = one passage
- table_row: one table row + table header + table metadata = one passage

Important:
- No gold evidence_text/evidence_full_page is used.
- Each passage keeps doc_uid so downstream retrieval can filter to the single
  FinanceBench document specified by the query.
- entity = year + company name
- entity_type = company
"""

import argparse
import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from fb_common import (
    clean_heading,
    entity_name,
    is_heading_line,
    is_markdown_table_line,
    is_table_separator,
    load_doc_manifest,
    make_dir,
    normalize_space,
    read_jsonl,
    split_long_paragraph,
    split_md_pages,
    split_table_cells,
    stable_hash,
    write_jsonl,
)


def build_paragraph_text(
    paragraph: str,
    meta: Dict[str, Any],
    page_num: Optional[int],
    section_path: List[str],
) -> str:
    section = " > ".join(section_path[-4:]) if section_path else ""
    prefix = [
        f"Company: {meta.get('company')}",
        f"Document: {meta.get('doc_name')}",
        f"Document type: {meta.get('doc_type')}",
        f"Document period: {meta.get('doc_period')}",
    ]
    if page_num is not None:
        prefix.append(f"Page: {page_num}")
    if section:
        prefix.append(f"Section: {section}")
    return "\n".join(prefix) + "\n\n" + paragraph.strip()


def build_table_row_text(
    row_cells: List[str],
    header_cells: List[str],
    meta: Dict[str, Any],
    page_num: Optional[int],
    section_path: List[str],
    table_title: str,
    table_metadata_lines: List[str],
) -> str:
    section = " > ".join(section_path[-4:]) if section_path else ""
    metadata = "\n".join([x for x in table_metadata_lines if x.strip()])
    row_text = " | ".join(row_cells)
    header_text = " | ".join(header_cells)

    lines = [
        f"Company: {meta.get('company')}",
        f"Document: {meta.get('doc_name')}",
        f"Document type: {meta.get('doc_type')}",
        f"Document period: {meta.get('doc_period')}",
    ]
    if page_num is not None:
        lines.append(f"Page: {page_num}")
    if section:
        lines.append(f"Section: {section}")
    if table_title:
        lines.append(f"Table title: {table_title}")
    if metadata:
        lines.append(f"Table metadata: {metadata}")
    lines.append(f"Table header: {header_text}")
    lines.append(f"Table row: {row_text}")
    return "\n".join(lines).strip()


def paragraph_to_passages(
    paragraph: str,
    meta: Dict[str, Any],
    page_num: Optional[int],
    section_path: List[str],
    passage_index_start: int,
    max_paragraph_chars: int,
) -> Tuple[List[Dict[str, Any]], int]:
    passages: List[Dict[str, Any]] = []
    paragraph = normalize_space(paragraph)
    if not paragraph:
        return passages, passage_index_start

    # Skip pure page numbers and very small artifacts.
    if re.fullmatch(r"\d{1,4}", paragraph):
        return passages, passage_index_start
    if len(paragraph) < 20 and not re.search(r"\d", paragraph):
        return passages, passage_index_start

    chunks = split_long_paragraph(paragraph, max_chars=max_paragraph_chars)
    idx = passage_index_start
    for local_i, chunk in enumerate(chunks):
        passage_id = f"fb_{meta['doc_uid']}_p{idx:06d}_{stable_hash(chunk, 8)}"
        passages.append(
            {
                "passage_id": passage_id,
                "doc_uid": meta["doc_uid"],
                "doc_name": meta.get("doc_name"),
                "company": meta.get("company"),
                "doc_type": meta.get("doc_type"),
                "doc_period": meta.get("doc_period"),
                "gics_sector": meta.get("gics_sector"),
                "doc_link": meta.get("doc_link"),
                "page": page_num,
                "passage_index": idx,
                "passage_type": "paragraph",
                "section_path": list(section_path),
                "table_title": None,
                "table_header": None,
                "table_metadata": None,
                "row_index_in_table": None,
                "entity": entity_name(meta.get("company"), meta.get("doc_period")),
                "entity_type": "company",
                "text": build_paragraph_text(chunk, meta, page_num, section_path),
                "raw_text": chunk,
            }
        )
        idx += 1
    return passages, idx


def table_to_passages(
    table_lines: List[str],
    meta: Dict[str, Any],
    page_num: Optional[int],
    section_path: List[str],
    table_title: str,
    table_metadata_lines: List[str],
    passage_index_start: int,
) -> Tuple[List[Dict[str, Any]], int]:
    passages: List[Dict[str, Any]] = []
    rows = []
    for line in table_lines:
        if is_table_separator(line):
            continue
        cells = split_table_cells(line)
        if any(cells):
            rows.append(cells)

    if not rows:
        return passages, passage_index_start

    header_cells = rows[0]
    data_rows = rows[1:] if len(rows) > 1 else rows

    idx = passage_index_start
    for row_i, row_cells in enumerate(data_rows):
        if len(row_cells) == 0 or all(not c for c in row_cells):
            continue
        row_text = " | ".join(row_cells)
        # Skip duplicate header rows.
        if normalize_space(row_text).lower() == normalize_space(" | ".join(header_cells)).lower():
            continue

        full_text = build_table_row_text(
            row_cells=row_cells,
            header_cells=header_cells,
            meta=meta,
            page_num=page_num,
            section_path=section_path,
            table_title=table_title,
            table_metadata_lines=table_metadata_lines,
        )
        passage_id = f"fb_{meta['doc_uid']}_p{idx:06d}_{stable_hash(full_text, 8)}"
        passages.append(
            {
                "passage_id": passage_id,
                "doc_uid": meta["doc_uid"],
                "doc_name": meta.get("doc_name"),
                "company": meta.get("company"),
                "doc_type": meta.get("doc_type"),
                "doc_period": meta.get("doc_period"),
                "gics_sector": meta.get("gics_sector"),
                "doc_link": meta.get("doc_link"),
                "page": page_num,
                "passage_index": idx,
                "passage_type": "table_row",
                "section_path": list(section_path),
                "table_title": table_title,
                "table_header": header_cells,
                "table_metadata": table_metadata_lines,
                "row_index_in_table": row_i,
                "entity": entity_name(meta.get("company"), meta.get("doc_period")),
                "entity_type": "company",
                "text": full_text,
                "raw_text": row_text,
                "table_row_cells": row_cells,
            }
        )
        idx += 1

    return passages, idx


def parse_md_to_passages_for_doc(
    md_path: Path,
    meta: Dict[str, Any],
    max_paragraph_chars: int = 3500,
) -> List[Dict[str, Any]]:
    md = md_path.read_text(encoding="utf-8", errors="ignore")
    pages = split_md_pages(md)

    all_passages: List[Dict[str, Any]] = []
    psg_idx = 0

    # Keep section path across pages.
    section_path: List[str] = []
    recent_non_table_lines: List[str] = []

    for page_num, page_text in pages:
        lines = page_text.splitlines()
        para_buf: List[str] = []
        i = 0

        def flush_paragraph() -> None:
            nonlocal para_buf, psg_idx, all_passages, recent_non_table_lines
            paragraph = "\n".join(para_buf).strip()
            para_buf = []
            if paragraph:
                new_psgs, psg_idx_new = paragraph_to_passages(
                    paragraph=paragraph,
                    meta=meta,
                    page_num=page_num,
                    section_path=section_path,
                    passage_index_start=psg_idx,
                    max_paragraph_chars=max_paragraph_chars,
                )
                if new_psgs:
                    all_passages.extend(new_psgs)
                    psg_idx = psg_idx_new
                    # For table metadata/title context, keep short preceding lines.
                    plain = normalize_space(paragraph)
                    if len(plain) <= 180:
                        recent_non_table_lines.append(plain)
                        recent_non_table_lines = recent_non_table_lines[-5:]

        while i < len(lines):
            line = lines[i]
            stripped = line.strip()

            if not stripped:
                flush_paragraph()
                i += 1
                continue

            # Table block.
            if is_markdown_table_line(stripped):
                flush_paragraph()
                table_lines: List[str] = []
                while i < len(lines) and is_markdown_table_line(lines[i].strip()):
                    table_lines.append(lines[i].strip())
                    i += 1

                # Use recent short lines and section headings as table metadata.
                table_title = ""
                if recent_non_table_lines:
                    table_title = recent_non_table_lines[-1]
                elif section_path:
                    table_title = section_path[-1]
                table_metadata_lines = recent_non_table_lines[-4:]

                new_psgs, psg_idx = table_to_passages(
                    table_lines=table_lines,
                    meta=meta,
                    page_num=page_num,
                    section_path=section_path,
                    table_title=table_title,
                    table_metadata_lines=table_metadata_lines,
                    passage_index_start=psg_idx,
                )
                all_passages.extend(new_psgs)
                continue

            # Heading.
            if is_heading_line(stripped):
                flush_paragraph()
                heading = clean_heading(stripped)
                if heading:
                    # Maintain a shallow path. Item/Part headings reset higher context.
                    if re.match(r"^(item|part)\s+", heading, re.I):
                        section_path = [heading]
                    else:
                        if not section_path or section_path[-1] != heading:
                            section_path.append(heading)
                            section_path = section_path[-4:]
                    recent_non_table_lines.append(heading)
                    recent_non_table_lines = recent_non_table_lines[-5:]
                i += 1
                continue

            para_buf.append(stripped)
            i += 1

        flush_paragraph()

    return all_passages


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", type=str, default="data")
    ap.add_argument("--out_dir", type=str, default=None)
    ap.add_argument("--doc_uid", type=str, default=None, help="Optional single-doc debug run.")
    ap.add_argument("--max_docs", type=int, default=None)
    ap.add_argument("--max_paragraph_chars", type=int, default=3500)
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    data_dir = Path(args.data_dir)
    out_dir = Path(args.out_dir) if args.out_dir else data_dir / "passages"
    make_dir(out_dir)
    per_doc_dir = out_dir / "by_doc"
    make_dir(per_doc_dir)

    docs = load_doc_manifest(data_dir)
    if args.doc_uid:
        docs = [d for d in docs if d.get("doc_uid") == args.doc_uid]
    if args.max_docs is not None:
        docs = docs[: args.max_docs]

    if not docs:
        raise RuntimeError("No docs found. Check data/manifests/doc_manifest.jsonl")

    all_passages: List[Dict[str, Any]] = []
    passage_manifest: List[Dict[str, Any]] = []

    for di, meta in enumerate(docs):
        doc_uid = meta["doc_uid"]
        md_path = Path(meta.get("md_path") or data_dir / "md" / f"{doc_uid}.md")
        if not md_path.exists():
            print(f"[WARN] missing md: {md_path}")
            continue

        out_doc_path = per_doc_dir / f"{doc_uid}_passages.jsonl"
        if out_doc_path.exists() and not args.overwrite:
            doc_passages = read_jsonl(out_doc_path)
        else:
            print(f"[{di+1}/{len(docs)}] Parsing {doc_uid}")
            doc_passages = parse_md_to_passages_for_doc(
                md_path=md_path,
                meta=meta,
                max_paragraph_chars=args.max_paragraph_chars,
            )
            write_jsonl(out_doc_path, doc_passages)

        all_passages.extend(doc_passages)
        n_para = sum(1 for p in doc_passages if p.get("passage_type") == "paragraph")
        n_table = sum(1 for p in doc_passages if p.get("passage_type") == "table_row")
        passage_manifest.append(
            {
                "doc_uid": doc_uid,
                "doc_name": meta.get("doc_name"),
                "company": meta.get("company"),
                "doc_period": meta.get("doc_period"),
                "md_path": str(md_path),
                "passages_path": str(out_doc_path),
                "num_passages": len(doc_passages),
                "num_paragraph_passages": n_para,
                "num_table_row_passages": n_table,
            }
        )

    write_jsonl(out_dir / "passages.jsonl", all_passages)
    write_jsonl(data_dir / "manifests" / "passage_manifest.jsonl", passage_manifest)

    print("\nDone.")
    print(f"Docs processed: {len(passage_manifest)}")
    print(f"Total passages: {len(all_passages)}")
    print(f"Paragraph passages: {sum(1 for p in all_passages if p.get('passage_type') == 'paragraph')}")
    print(f"Table-row passages: {sum(1 for p in all_passages if p.get('passage_type') == 'table_row')}")
    print(f"Output: {out_dir / 'passages.jsonl'}")


if __name__ == "__main__":
    main()
