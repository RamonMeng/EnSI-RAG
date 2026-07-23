#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Download FinanceBench PDFs from the official Hugging Face dataset and convert
the unique documents into Markdown files.

This script is intentionally only for corpus preparation:
- It loads the 150 open-source FinanceBench rows from Hugging Face.
- It downloads the PDF for each unique doc_name/doc_link.
- It converts each PDF to Markdown.
- It writes query-level and document-level manifests.

It does NOT use evidence_text or evidence_text_full_page as the corpus, because
that would leak oracle/gold evidence into retrieval.
"""

import argparse
import hashlib
import json
import os
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple
from urllib.parse import quote

import requests
from datasets import load_dataset
from requests.adapters import HTTPAdapter
from tqdm import tqdm
from urllib3.util.retry import Retry


HF_DATASET_NAME = "PatronusAI/financebench"


def make_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def sanitize_filename(name: str, max_len: int = 160) -> str:
    name = str(name or "unknown")
    name = name.strip()
    name = re.sub(r"[^\w\-.]+", "_", name)
    name = re.sub(r"_+", "_", name)
    name = name.strip("._")
    if not name:
        name = "unknown"
    return name[:max_len]


def short_hash(text: str, n: int = 10) -> str:
    return hashlib.sha1(str(text).encode("utf-8")).hexdigest()[:n]


def jsonable(x: Any) -> Any:
    """Make objects JSON serializable."""
    if isinstance(x, dict):
        return {str(k): jsonable(v) for k, v in x.items()}
    if isinstance(x, list):
        return [jsonable(v) for v in x]
    if isinstance(x, tuple):
        return [jsonable(v) for v in x]
    try:
        json.dumps(x)
        return x
    except TypeError:
        return str(x)


def write_jsonl(path: Path, rows: Iterable[Dict[str, Any]]) -> None:
    make_dir(path.parent)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(jsonable(row), ensure_ascii=False) + "\n")


def read_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def build_session() -> requests.Session:
    session = requests.Session()
    retry = Retry(
        total=5,
        connect=5,
        read=5,
        status=5,
        backoff_factor=1.5,
        status_forcelist=(429, 500, 502, 503, 504),
        allowed_methods=("GET", "HEAD"),
        raise_on_status=False,
    )
    adapter = HTTPAdapter(max_retries=retry, pool_connections=16, pool_maxsize=16)
    session.mount("http://", adapter)
    session.mount("https://", adapter)
    session.headers.update(
        {
            "User-Agent": (
                "Mozilla/5.0 FinanceBench-EnSI-RAG PDF downloader "
                "(research use; compatible)"
            )
        }
    )
    return session


def looks_like_pdf(path: Path) -> bool:
    if not path.exists() or path.stat().st_size < 1024:
        return False
    try:
        with path.open("rb") as f:
            head = f.read(8)
        return head.startswith(b"%PDF")
    except Exception:
        return False


def candidate_pdf_urls(doc_name: str, doc_link: str) -> List[str]:
    """
    Try the official row doc_link first.
    Add GitHub/HF repository fallbacks because FinanceBench also hosts PDFs there.
    """
    urls = []

    if doc_link:
        urls.append(doc_link)

    filename = f"{doc_name}.pdf"
    encoded = quote(filename)

    github_raw = (
        "https://raw.githubusercontent.com/patronus-ai/financebench/main/pdfs/"
        + encoded
    )
    hf_resolve = (
        "https://huggingface.co/datasets/PatronusAI/financebench/resolve/main/pdfs/"
        + encoded
    )

    urls.append(github_raw)
    urls.append(hf_resolve)

    # Deduplicate while preserving order.
    seen = set()
    out = []
    for u in urls:
        if u and u not in seen:
            out.append(u)
            seen.add(u)
    return out


def download_pdf(
    session: requests.Session,
    urls: List[str],
    out_path: Path,
    force: bool = False,
    sleep_seconds: float = 0.2,
) -> Tuple[bool, str]:
    if out_path.exists() and looks_like_pdf(out_path) and not force:
        return True, "exists"

    make_dir(out_path.parent)
    tmp_path = out_path.with_suffix(out_path.suffix + ".tmp")

    last_error = ""
    for url in urls:
        try:
            with session.get(url, stream=True, timeout=90) as r:
                status = r.status_code
                ctype = r.headers.get("content-type", "")
                if status != 200:
                    last_error = f"status={status} url={url}"
                    continue

                with tmp_path.open("wb") as f:
                    for chunk in r.iter_content(chunk_size=1024 * 1024):
                        if chunk:
                            f.write(chunk)

                if looks_like_pdf(tmp_path):
                    tmp_path.replace(out_path)
                    time.sleep(sleep_seconds)
                    return True, f"downloaded:{url}"

                size = tmp_path.stat().st_size if tmp_path.exists() else 0
                last_error = (
                    f"not_pdf size={size} content_type={ctype} url={url}"
                )
                if tmp_path.exists():
                    tmp_path.unlink()

        except Exception as e:
            last_error = f"{type(e).__name__}: {e} url={url}"
            if tmp_path.exists():
                tmp_path.unlink()

    return False, last_error


def yaml_escape(value: Any) -> str:
    if value is None:
        return '""'
    s = str(value).replace("\n", " ").replace("\r", " ").strip()
    s = s.replace('"', '\\"')
    return f'"{s}"'


def markdown_frontmatter(doc_meta: Dict[str, Any]) -> str:
    fields = [
        "doc_uid",
        "doc_name",
        "company",
        "doc_type",
        "doc_period",
        "gics_sector",
        "doc_link",
        "source_dataset",
        "n_queries",
    ]
    lines = ["---"]
    for k in fields:
        lines.append(f"{k}: {yaml_escape(doc_meta.get(k))}")
    query_ids = doc_meta.get("financebench_ids", [])
    lines.append("financebench_ids:")
    for qid in query_ids:
        lines.append(f"  - {yaml_escape(qid)}")
    lines.append("---")
    return "\n".join(lines) + "\n\n"


def convert_pdf_to_markdown_pymupdf4llm(pdf_path: Path) -> str:
    """
    Preferred conversion backend.
    pymupdf4llm usually preserves layout better than raw text extraction and
    often converts tables into Markdown-like table structures.
    """
    import pymupdf4llm  # type: ignore

    # Newer versions support page_chunks=True and show_progress.
    try:
        chunks = pymupdf4llm.to_markdown(
            str(pdf_path),
            page_chunks=True,
            show_progress=False,
        )
    except TypeError:
        chunks = pymupdf4llm.to_markdown(str(pdf_path), page_chunks=True)

    if isinstance(chunks, list):
        parts = []
        for i, ch in enumerate(chunks, start=1):
            if isinstance(ch, dict):
                meta = ch.get("metadata", {}) or {}
                page_no = meta.get("page") or meta.get("page_number") or i
                text = (
                    ch.get("text")
                    or ch.get("markdown")
                    or ch.get("content")
                    or ""
                )
            else:
                page_no = i
                text = str(ch)

            parts.append(f"\n\n<!-- page: {page_no} -->\n\n{text.strip()}\n")
        return "\n".join(parts).strip() + "\n"

    # Some versions return a single markdown string.
    return str(chunks).strip() + "\n"


def convert_pdf_to_markdown_fallback(pdf_path: Path) -> str:
    """
    Fallback: extract sorted page text using PyMuPDF.
    This is less good for tables, so install pymupdf4llm whenever possible.
    """
    import fitz  # type: ignore

    doc = fitz.open(str(pdf_path))
    parts = []
    for i, page in enumerate(doc, start=1):
        text = page.get_text("text", sort=True)
        text = text.strip()
        parts.append(f"\n\n<!-- page: {i} -->\n\n{text}\n")
    return "\n".join(parts).strip() + "\n"


def convert_pdf_to_markdown(pdf_path: Path) -> Tuple[bool, str, str]:
    """
    Returns:
        ok, markdown_text_or_empty, backend_or_error
    """
    try:
        md = convert_pdf_to_markdown_pymupdf4llm(pdf_path)
        if md.strip():
            return True, md, "pymupdf4llm"
    except Exception as e:
        first_error = f"pymupdf4llm_failed:{type(e).__name__}:{e}"

    try:
        md = convert_pdf_to_markdown_fallback(pdf_path)
        if md.strip():
            return True, md, "pymupdf_fallback"
    except Exception as e:
        return False, "", f"{first_error}; fallback_failed:{type(e).__name__}:{e}"

    return False, "", f"{first_error}; empty_markdown"


def build_doc_uid(row: Dict[str, Any]) -> str:
    doc_name = row.get("doc_name") or "unknown_doc"
    doc_link = row.get("doc_link") or ""
    return f"{sanitize_filename(doc_name)}__{short_hash(doc_link)}"


def load_financebench_rows(
    split: str,
    start: int,
    limit: Optional[int],
    subset_label: Optional[str],
) -> List[Dict[str, Any]]:
    ds = load_dataset(HF_DATASET_NAME, split=split)
    rows = [dict(x) for x in ds]

    if subset_label:
        filtered = []
        for r in rows:
            label = r.get("dataset_subset_label")
            if str(label) == subset_label:
                filtered.append(r)
        rows = filtered

    if start < 0:
        raise ValueError("--start must be >= 0")
    selected = rows[start:] if limit is None else rows[start : start + limit]
    for offset, row in enumerate(selected):
        row["_financebench_row_index"] = start + offset
    return selected


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out_dir", type=str, default="data")
    parser.add_argument("--split", type=str, default="train")
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--limit", type=int, default=150)
    parser.add_argument(
        "--subset_label",
        type=str,
        default=None,
        help="Optional filter, e.g. OPEN_SOURCE. Usually not needed because HF already has 150 rows.",
    )
    parser.add_argument("--force_download", action="store_true")
    parser.add_argument("--force_convert", action="store_true")
    parser.add_argument("--sleep_seconds", type=float, default=0.2)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    raw_dir = out_dir / "raw"
    pdf_dir = out_dir / "pdfs"
    md_dir = out_dir / "md"
    manifest_dir = out_dir / "manifests"
    log_dir = out_dir / "logs"

    for d in [raw_dir, pdf_dir, md_dir, manifest_dir, log_dir]:
        make_dir(d)

    print(f"[1] Loading Hugging Face dataset: {HF_DATASET_NAME} split={args.split}")
    rows = load_financebench_rows(
        split=args.split,
        start=args.start,
        limit=args.limit,
        subset_label=args.subset_label,
    )
    print(f"Loaded rows: {len(rows)}")

    raw_jsonl = raw_dir / "financebench_hf_rows.jsonl"
    write_jsonl(raw_jsonl, rows)
    print(f"Wrote raw rows: {raw_jsonl}")

    # Build unique documents.
    docs: Dict[str, Dict[str, Any]] = {}
    query_manifest_rows: List[Dict[str, Any]] = []

    for idx, row in enumerate(rows):
        row_index = int(row.get("_financebench_row_index", idx))
        doc_uid = build_doc_uid(row)
        financebench_id = row.get("financebench_id") or f"row_{idx:05d}"
        doc_name = row.get("doc_name")
        doc_link = row.get("doc_link")

        if doc_uid not in docs:
            docs[doc_uid] = {
                "doc_uid": doc_uid,
                "doc_name": doc_name,
                "company": row.get("company"),
                "doc_type": row.get("doc_type"),
                "doc_period": row.get("doc_period"),
                "gics_sector": row.get("gics_sector"),
                "doc_link": doc_link,
                "source_dataset": HF_DATASET_NAME,
                "financebench_ids": [],
                "row_indices": [],
                "pdf_path": str(pdf_dir / f"{doc_uid}.pdf"),
                "md_path": str(md_dir / f"{doc_uid}.md"),
            }

        docs[doc_uid]["financebench_ids"].append(financebench_id)
        docs[doc_uid]["row_indices"].append(row_index)

        query_manifest_rows.append(
            {
                "row_index": row_index,
                "financebench_id": financebench_id,
                "company": row.get("company"),
                "doc_name": doc_name,
                "doc_uid": doc_uid,
                "doc_type": row.get("doc_type"),
                "doc_period": row.get("doc_period"),
                "gics_sector": row.get("gics_sector"),
                "doc_link": doc_link,
                "pdf_path": str(pdf_dir / f"{doc_uid}.pdf"),
                "md_path": str(md_dir / f"{doc_uid}.md"),
                "question_type": row.get("question_type"),
                "question_reasoning": row.get("question_reasoning"),
                "domain_question_num": row.get("domain_question_num"),
                "dataset_subset_label": row.get("dataset_subset_label"),
                "question": row.get("question"),
                "answer": row.get("answer"),
                "justification": row.get("justification"),
            }
        )

    print(f"Unique documents: {len(docs)}")

    session = build_session()

    failures: List[Dict[str, Any]] = []

    print("[2] Downloading PDFs")
    for doc_uid, meta in tqdm(docs.items(), total=len(docs)):
        pdf_path = Path(meta["pdf_path"])
        urls = candidate_pdf_urls(
            doc_name=str(meta.get("doc_name") or ""),
            doc_link=str(meta.get("doc_link") or ""),
        )
        ok, status = download_pdf(
            session=session,
            urls=urls,
            out_path=pdf_path,
            force=args.force_download,
            sleep_seconds=args.sleep_seconds,
        )
        meta["download_ok"] = ok
        meta["download_status"] = status
        meta["candidate_urls"] = urls

        if not ok:
            failures.append(
                {
                    "stage": "download",
                    "doc_uid": doc_uid,
                    "doc_name": meta.get("doc_name"),
                    "doc_link": meta.get("doc_link"),
                    "status": status,
                    "candidate_urls": urls,
                }
            )

    print("[3] Converting PDFs to Markdown")
    for doc_uid, meta in tqdm(docs.items(), total=len(docs)):
        if not meta.get("download_ok"):
            meta["convert_ok"] = False
            meta["convert_status"] = "skipped_download_failed"
            continue

        pdf_path = Path(meta["pdf_path"])
        md_path = Path(meta["md_path"])

        if md_path.exists() and md_path.stat().st_size > 1000 and not args.force_convert:
            meta["convert_ok"] = True
            meta["convert_status"] = "exists"
            continue

        ok, md_text, status = convert_pdf_to_markdown(pdf_path)
        meta["convert_ok"] = ok
        meta["convert_status"] = status

        if ok:
            doc_meta_for_frontmatter = dict(meta)
            doc_meta_for_frontmatter["n_queries"] = len(meta.get("financebench_ids", []))
            final_md = markdown_frontmatter(doc_meta_for_frontmatter) + md_text
            make_dir(md_path.parent)
            md_path.write_text(final_md, encoding="utf-8")
        else:
            failures.append(
                {
                    "stage": "convert",
                    "doc_uid": doc_uid,
                    "doc_name": meta.get("doc_name"),
                    "pdf_path": str(pdf_path),
                    "status": status,
                }
            )

    # Finalize manifests.
    doc_manifest_rows = []
    for doc_uid, meta in docs.items():
        m = dict(meta)
        m["n_queries"] = len(m.get("financebench_ids", []))
        doc_manifest_rows.append(m)

    query_manifest_path = manifest_dir / "query_manifest.jsonl"
    doc_manifest_path = manifest_dir / "doc_manifest.jsonl"
    failures_path = log_dir / "download_convert_failures.jsonl"

    write_jsonl(query_manifest_path, query_manifest_rows)
    write_jsonl(doc_manifest_path, doc_manifest_rows)
    write_jsonl(failures_path, failures)

    n_download_ok = sum(1 for m in doc_manifest_rows if m.get("download_ok"))
    n_convert_ok = sum(1 for m in doc_manifest_rows if m.get("convert_ok"))

    print("\nDone.")
    print(f"Rows: {len(rows)}")
    print(f"Unique docs: {len(doc_manifest_rows)}")
    print(f"PDF download ok: {n_download_ok}/{len(doc_manifest_rows)}")
    print(f"Markdown convert ok: {n_convert_ok}/{len(doc_manifest_rows)}")
    print(f"Query manifest: {query_manifest_path}")
    print(f"Doc manifest: {doc_manifest_path}")
    print(f"Failures: {failures_path}")

    if failures:
        print("\nSome files failed. Check the failures JSONL above.")
        sys.exit(1)


if __name__ == "__main__":
    main()
