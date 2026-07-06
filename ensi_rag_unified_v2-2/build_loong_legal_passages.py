from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
from typing import Any, Dict, Iterable, List, Optional, Tuple

try:
    from tqdm import tqdm
except Exception:  # pragma: no cover
    def tqdm(x, **kwargs):
        return x


DEFAULT_LOONG_PATH = "../data/loong.jsonl"
DEFAULT_LEGAL_JSON_PATH = "../data/doc/legal/legal.json"


def read_jsonl(path: str) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def write_jsonl(path: str, rows: Iterable[Dict[str, Any]]) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def load_json(path: str) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def stable_hash(text: str, length: int = 12) -> str:
    return hashlib.md5(text.encode("utf-8")).hexdigest()[:length]


def normalize_space(text: Any) -> str:
    if text is None:
        return ""
    return re.sub(r"\s+", "", str(text)).strip()


def normalize_display_space(text: Any) -> str:
    if text is None:
        return ""
    return re.sub(r"[ \t\r\f\v]+", " ", str(text)).strip()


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


def normalize_title_for_match(text: Any) -> str:
    s = normalize_space(text)
    s = s.replace("...", "").replace("…", "")
    s = re.sub(r"[《》<>（）()【】\[\]{}，,。.;；:：'\"“”‘’\-—_+\s]", "", s)
    return s


def strip_ellipsis_title(title: str) -> str:
    title = title.strip()
    if title.endswith("..."):
        return title[:-3].strip()
    if title.endswith("…"):
        return title[:-1].strip()
    return title


def resolve_legal_title(doc_title: str, legal_docs: Dict[str, Any]) -> Tuple[Optional[str], str, List[str]]:
    if doc_title in legal_docs:
        return doc_title, "exact", []
    prefix = strip_ellipsis_title(doc_title)
    if prefix != doc_title:
        candidates = [k for k in legal_docs.keys() if k.startswith(prefix)]
        if len(candidates) == 1:
            return candidates[0], "ellipsis_prefix_unique", candidates
        if len(candidates) > 1:
            return sorted(candidates, key=len)[0], "ellipsis_prefix_multiple_shortest", sorted(candidates, key=len)[:10]
    n_doc = normalize_title_for_match(doc_title)
    exact_norm = [k for k in legal_docs.keys() if normalize_title_for_match(k) == n_doc]
    if len(exact_norm) == 1:
        return exact_norm[0], "normalized_exact", exact_norm
    if len(exact_norm) > 1:
        return sorted(exact_norm, key=len)[0], "normalized_exact_multiple_shortest", exact_norm[:10]
    if len(n_doc) >= 12:
        contains = [k for k in legal_docs.keys() if n_doc in normalize_title_for_match(k) or normalize_title_for_match(k) in n_doc]
        if len(contains) == 1:
            return contains[0], "normalized_contains_unique", contains
        if len(contains) > 1:
            return sorted(contains, key=len)[0], "normalized_contains_multiple_shortest", sorted(contains, key=len)[:10]
    return None, "missing", []


def legal_metadata_lines(title: str, meta: Dict[str, Any], doc_label: str) -> List[str]:
    combined_case = meta.get("combined_case") or make_combined_case(meta.get("sub_case"), meta.get("subsub_case"))
    fields = [
        ("DOC_LABEL", doc_label),
        ("TITLE", title),
        ("ENTITY", title),
        ("ENTITY_TYPE", normalize_legal_type(meta.get("legal_type", ""))),
        ("CASE", meta.get("case", "")),
        ("SUB_CASE", meta.get("sub_case", "")),
        ("SUBSUB_CASE", meta.get("subsub_case", "")),
        ("COMBINED_CASE", combined_case),
        ("COURT", meta.get("court", "")),
        ("NUMBER", meta.get("number", "")),
        ("RESULT", meta.get("result", "")),
    ]
    return [f"{k}: {v}" for k, v in fields if str(v).strip()]


def make_legal_passage_text(title: str, meta: Dict[str, Any], doc_label: str, content: str = "") -> str:
    lines = legal_metadata_lines(title, meta, doc_label)
    if content.strip():
        lines.append("CONTENT:\n" + content.strip())
    return "\n".join(lines)


def build_loong_legal_passages(
    loong_path: str = DEFAULT_LOONG_PATH,
    legal_json_path: str = DEFAULT_LEGAL_JSON_PATH,
    output_dir: str = "data/loong_legal",
    start_legal_query: int = 0,
    limit_legal_queries: Optional[int] = 5,
    content_chars: int = 0,
) -> None:
    """Build Loong Legal passages using the meeting-update policy.

    Legal indexing is metadata-first. Each query document becomes one passage whose main
    evidence is legal metadata. The full legal content is not split; it is only attached as
    a coarse CONTENT block/aspect for fallback retrieval/debugging.
    """
    os.makedirs(output_dir, exist_ok=True)
    passages_path = os.path.join(output_dir, "passages.jsonl")
    query_map_path = os.path.join(output_dir, "query_passage_map.jsonl")
    missing_path = os.path.join(output_dir, "missing_legal_docs.json")

    loong_rows = read_jsonl(loong_path)
    legal_queries: List[Tuple[int, Dict[str, Any]]] = [
        (i, row)
        for i, row in enumerate(loong_rows)
        if row.get("type") == "legal" and row.get("language") == "zh"
    ]
    selected = legal_queries[start_legal_query:]
    if limit_legal_queries is not None:
        selected = selected[:limit_legal_queries]

    legal_docs = load_json(legal_json_path)
    passages: List[Dict[str, Any]] = []
    query_maps: List[Dict[str, Any]] = []
    missing_docs: List[Dict[str, Any]] = []

    for selected_idx, (global_query_index, query) in enumerate(tqdm(selected, desc="Building legal passages", unit="query")):
        doc_titles = query.get("doc", []) or []
        if isinstance(doc_titles, str):
            doc_titles = [doc_titles]
        passage_ids: List[str] = []
        doc_entries: List[Dict[str, Any]] = []

        for doc_pos, raw_title in enumerate(doc_titles, start=1):
            doc_label = f"判决文书{doc_pos}"
            resolved_title, resolve_method, candidates = resolve_legal_title(str(raw_title), legal_docs)
            raw_content = ""
            if resolved_title is None:
                meta: Dict[str, Any] = {
                    "case": "", "sub_case": "", "subsub_case": "", "combined_case": "",
                    "court": "", "legal_type": "", "number": "", "result": "",
                }
                title_for_passage = str(raw_title)
                missing_docs.append({
                    "selected_query_index": selected_idx,
                    "global_query_index": global_query_index,
                    "query_id": query.get("id"),
                    "doc_order": doc_pos,
                    "doc_label": doc_label,
                    "raw_title": raw_title,
                    "resolve_method": resolve_method,
                    "candidates": candidates,
                })
            else:
                source_meta = legal_docs.get(resolved_title, {}) or {}
                sub_case = normalize_category_value(source_meta.get("sub_case", ""))
                subsub_case = normalize_category_value(source_meta.get("subsub_case", ""))
                meta = {
                    "case": normalize_category_value(source_meta.get("case", "")),
                    "sub_case": sub_case,
                    "subsub_case": subsub_case,
                    "combined_case": make_combined_case(sub_case, subsub_case),
                    "court": source_meta.get("court", ""),
                    "legal_type": normalize_legal_type(source_meta.get("legal_type", "")),
                    "number": source_meta.get("number", ""),
                    "result": str(source_meta.get("result", "")).strip(),
                }
                raw_content = str(source_meta.get("content", "") or "")
                title_for_passage = resolved_title

            doc_hash_base = str(query.get("id", "")) + str(raw_title) + str(doc_pos)
            passage_id = f"legal_q{global_query_index:06d}_d{doc_pos:03d}_{stable_hash(doc_hash_base)}"
            passage = {
                "passage_id": passage_id,
                "passage_type": "legal_metadata_content",
                "dataset_type": "legal",
                "query_index": global_query_index,
                "selected_query_index": selected_idx,
                "query_id": query.get("id"),
                "doc_order": doc_pos,
                "doc_label": doc_label,
                "doc_id": title_for_passage,
                "title": title_for_passage,
                "raw_query_doc_title": raw_title,
                "resolved": resolved_title is not None,
                "resolve_method": resolve_method,
                "case": meta.get("case", ""),
                "sub_case": meta.get("sub_case", ""),
                "subsub_case": meta.get("subsub_case", ""),
                "combined_case": meta.get("combined_case", ""),
                "court": meta.get("court", ""),
                "legal_type": meta.get("legal_type", ""),
                "number": meta.get("number", ""),
                "result": meta.get("result", ""),
                "content": raw_content,
                "text": make_legal_passage_text(title_for_passage, meta, doc_label, raw_content if content_chars != 0 else ""),
            }
            passages.append(passage)
            passage_ids.append(passage_id)
            doc_entries.append({
                "doc_order": doc_pos,
                "doc_label": doc_label,
                "raw_title": raw_title,
                "title": title_for_passage,
                "passage_id": passage_id,
                "resolved": resolved_title is not None,
                "resolve_method": resolve_method,
            })

        query_maps.append({
            "selected_query_index": selected_idx,
            "global_query_index": global_query_index,
            "query_id": query.get("id"),
            "question": query.get("question", ""),
            "instruction": query.get("instruction", ""),
            "answer": query.get("answer"),
            "gold_answer": query.get("answer"),
            "level": query.get("level"),
            "set": query.get("set"),
            "length": query.get("length"),
            "doc": doc_titles,
            "documents": doc_entries,
            "passage_ids": passage_ids,
            "row": query,
        })

    write_jsonl(passages_path, passages)
    write_jsonl(query_map_path, query_maps)
    with open(missing_path, "w", encoding="utf-8") as f:
        json.dump(missing_docs, f, ensure_ascii=False, indent=2)

    print(f"Selected legal queries: {len(selected)}")
    print(f"Built legal passages: {len(passages)}")
    print("Passage policy: one metadata/content passage per legal document; content is coarse fallback only")
    print(f"Missing/unresolved docs: {len(missing_docs)}")
    print(f"Passages: {passages_path}")
    print(f"Query map: {query_map_path}")
    print(f"Missing docs: {missing_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Build Loong legal metadata/content passages.")
    parser.add_argument("--loong_path", type=str, default=DEFAULT_LOONG_PATH)
    parser.add_argument("--legal_json_path", type=str, default=DEFAULT_LEGAL_JSON_PATH)
    parser.add_argument("--output_dir", type=str, default="data/loong_legal")
    parser.add_argument("--start_legal_query", type=int, default=0)
    parser.add_argument("--limit_legal_queries", type=int, default=5)
    parser.add_argument("--content_chars", type=int, default=0, help="0 keeps only metadata in text; nonzero appends full content as one coarse block.")
    args = parser.parse_args()
    build_loong_legal_passages(
        loong_path=args.loong_path,
        legal_json_path=args.legal_json_path,
        output_dir=args.output_dir,
        start_legal_query=args.start_legal_query,
        limit_legal_queries=args.limit_legal_queries,
        content_chars=args.content_chars,
    )


if __name__ == "__main__":
    main()
