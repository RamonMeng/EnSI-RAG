from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
from difflib import SequenceMatcher
from typing import Any, Dict, List, Optional, Tuple

try:
    from tqdm import tqdm
except ImportError:
    def tqdm(x, **kwargs):
        return x


DEFAULT_PASSAGES_PATH = "data/loong_paper/passages.jsonl"
DEFAULT_OUTPUT_DIR = "data/loong_paper/paper_records"


def normalize_space(text: Any) -> str:
    if text is None:
        return ""
    return " ".join(str(text).replace("\u00a0", " ").strip().split())


def clean_title(title: Any) -> str:
    title = normalize_space(title)
    title = re.sub(r"^#+\s*", "", title).strip()
    return title


def display_title(title: Any) -> str:
    t = clean_title(title)
    return f"# {t}" if t else ""


def normalize_key(text: Any) -> str:
    text = clean_title(text).lower()
    text = text.replace("&", " and ")
    text = re.sub(r"[\u2010-\u2015]", "-", text)
    text = re.sub(r"[^a-z0-9]+", " ", text)
    return " ".join(text.split())


def normalize_arxiv_id(text: Any) -> str:
    s = normalize_space(text)
    m = re.search(r"(\d{4}\.\d{4,5})(?:v\d+)?", s, flags=re.I)
    return m.group(1) if m else s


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


def write_jsonl(path: str, records: List[Dict[str, Any]]) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def build_aliases(passage: Dict[str, Any]) -> List[str]:
    aliases: List[str] = []
    title = passage.get("source_title", "")
    clean = clean_title(title)
    if title:
        aliases.append(display_title(title))
    if clean:
        aliases.append(clean)
    arxiv_id = normalize_arxiv_id(passage.get("arxiv_id", ""))
    if arxiv_id:
        aliases.append(arxiv_id)
    doc_id = normalize_space(passage.get("doc_id", ""))
    if doc_id:
        aliases.append(doc_id)
        aliases.append(os.path.splitext(doc_id)[0])
    requested = normalize_space(passage.get("requested_doc_name", ""))
    if requested:
        aliases.append(requested)
        aliases.append(os.path.splitext(requested)[0])
    out: List[str] = []
    seen = set()
    for a in aliases:
        a = normalize_space(a)
        if not a:
            continue
        k = normalize_key(a) or a.lower()
        if k not in seen:
            seen.add(k)
            out.append(a)
    return out


def make_record_id(entity_id: str, association_name: str, value: str, passage_id: str, direction: str = "") -> str:
    raw = json.dumps(
        {
            "entity_id": entity_id,
            "association_name": association_name,
            "value": value,
            "passage_id": passage_id,
            "direction": direction,
        },
        sort_keys=True,
        ensure_ascii=False,
    )
    return "paperrec_" + make_hash(raw, 16)


def base_record(
    passage: Dict[str, Any],
    association_kind: str,
    association_name: str,
    association_value: str,
    evidence_snippet: str = "",
    match_method: str = "",
    value_entity_id: str = "",
    value_title: str = "",
    value_aliases: Optional[List[str]] = None,
) -> Dict[str, Any]:
    entity_title = display_title(passage.get("source_title", ""))
    entity_id = normalize_arxiv_id(passage.get("arxiv_id", "")) or normalize_space(passage.get("doc_id", ""))
    passage_id = normalize_space(passage.get("passage_id", ""))
    value_aliases = value_aliases or []
    record_id = make_record_id(entity_id, association_name, association_value, passage_id, value_entity_id)
    return {
        "record_id": record_id,
        "dataset_type": "paper",
        "entity_id": entity_id,
        "entity": entity_title,
        "entity_names": build_aliases(passage),
        "entity_norms": [normalize_key(x) for x in build_aliases(passage) if normalize_key(x)],
        "entity_title": entity_title,
        "entity_clean_title": clean_title(entity_title),
        "entity_aliases": build_aliases(passage),
        "entity_type": "paper",
        "association_kind": association_kind,  # property | relation | aspect
        "association_name": association_name,
        "association_norm": normalize_key(association_name),
        "association_value": normalize_space(association_value),
        "association_text": f"{association_name}: {normalize_space(association_value)}",
        "association_value_norm": normalize_key(association_value) or normalize_arxiv_id(association_value),
        "value_entity_id": value_entity_id,
        "value_title": value_title,
        "value_clean_title": clean_title(value_title),
        "value_aliases": value_aliases,
        "passage_id": passage_id,
        "doc_id": passage.get("doc_id", ""),
        "arxiv_id": passage.get("arxiv_id", ""),
        "source_file": passage.get("source_file", ""),
        "passage_type": passage.get("passage_type", "paper_metadata_references"),
        "evidence_snippet": normalize_space(evidence_snippet),
        "match_method": match_method,
        "index_key": f"[{entity_title}][paper][{association_name}: {normalize_space(association_value)}]",
        "text": passage.get("text", ""),
        "references_text": passage.get("references_text", passage.get("reference", "")),
    }


def arxiv_patterns(arxiv_id: str) -> List[re.Pattern[str]]:
    arxiv_id = normalize_arxiv_id(arxiv_id)
    if not arxiv_id:
        return []
    escaped = re.escape(arxiv_id)
    # Allow optional spaces around punctuation in parsed references: 2401 . 02385
    spaced = re.escape(arxiv_id).replace(r"\.", r"\s*\.\s*")
    return [
        re.compile(rf"(?i)\barxiv\s*:?\s*{spaced}(?:v\d+)?\b"),
        re.compile(rf"(?i)\b{spaced}(?:v\d+)?\b"),
        re.compile(rf"(?i)\b{escaped}(?:v\d+)?\b"),
    ]


def title_variants(title: str) -> List[str]:
    clean = clean_title(title)
    variants = [clean]
    variants.append(clean.replace("-", " "))
    variants.append(clean.replace(":", " "))
    variants.append(re.sub(r"\s*:\s*", ": ", clean))
    # Do not use short acronyms as canonical extracted titles; titles in output
    # must remain full names. These variants are only for matching snippets.
    out: List[str] = []
    seen = set()
    for v in variants:
        v = normalize_space(v)
        k = normalize_key(v)
        if v and k and k not in seen:
            seen.add(k)
            out.append(v)
    return out


def split_reference_entries(reference_text: str) -> List[Tuple[int, int, str]]:
    """Return approximate reference entries with start/end offsets.

    The splitter is intentionally conservative. It supports numbered references,
    author-year entries separated by blank lines, and markdown-converted lists.
    """
    text = reference_text or ""
    if not text:
        return []
    # Normalize line endings but preserve offsets by working with regex spans.
    entry_start_re = re.compile(r"(?m)^(?:\s*\[\d+\]\s+|\s*\d+\.\s+|\s*[-*]\s+)?[A-Z0-9][^\n]{10,}")
    starts = [m.start() for m in entry_start_re.finditer(text)]
    # Filter out headings like "## References".
    starts = [s for s in starts if not re.match(r"\s*#{1,6}\s*(references|bibliography)\b", text[s:s+80], flags=re.I)]
    if len(starts) >= 2:
        entries: List[Tuple[int, int, str]] = []
        for i, start in enumerate(starts):
            end = starts[i + 1] if i + 1 < len(starts) else len(text)
            chunk = text[start:end].strip()
            if len(chunk) >= 20:
                entries.append((start, end, chunk))
        return entries
    # Fallback: paragraphs separated by blank lines.
    entries = []
    for m in re.finditer(r"(?s)(?:^|\n\s*\n)(.+?)(?=\n\s*\n|$)", text):
        chunk = m.group(1).strip()
        if len(chunk) >= 20 and not re.match(r"^#{1,6}\s*(references|bibliography)\b", chunk, flags=re.I):
            entries.append((m.start(1), m.end(1), chunk))
    if entries:
        return entries
    return [(0, len(text), text.strip())]


def snippet_around(text: str, start: int, end: int, window: int = 500) -> str:
    left = max(0, start - window)
    right = min(len(text), end + window)
    snippet = text[left:right]
    # Expand to line boundaries when possible.
    l2 = snippet.find("\n")
    if l2 != -1 and left != 0:
        snippet = snippet[l2 + 1:]
    r2 = snippet.rfind("\n")
    if r2 != -1 and right != len(text):
        snippet = snippet[:r2]
    return snippet.strip()


def find_candidate_in_references(source_ref_text: str, target: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """Deterministically detect whether source references target.

    Priority: arXiv ID exact > full-title normalized substring > fuzzy title.
    This function only finds evidence; final answering still reads the original
    passage/snippet.
    """
    ref_text = source_ref_text or ""
    if not ref_text:
        return None

    target_arxiv = normalize_arxiv_id(target.get("arxiv_id", ""))
    entries = split_reference_entries(ref_text)

    # 1) arXiv ID exact/flexible match.
    for pat in arxiv_patterns(target_arxiv):
        m = pat.search(ref_text)
        if m:
            # Prefer the full reference entry containing the match.
            entry_text = ""
            for start, end, chunk in entries:
                if start <= m.start() < end:
                    entry_text = chunk
                    break
            return {
                "matched": True,
                "method": "arxiv_id",
                "matched_value": target_arxiv,
                "start": m.start(),
                "end": m.end(),
                "snippet": entry_text or snippet_around(ref_text, m.start(), m.end()),
            }

    # 2) normalized full title substring.
    target_title = display_title(target.get("source_title", ""))
    target_norm = normalize_key(target_title)
    if target_norm:
        ref_norm = normalize_key(ref_text)
        if target_norm and target_norm in ref_norm:
            # Find an entry whose normalized text contains the target title.
            for start, end, chunk in entries:
                if target_norm in normalize_key(chunk):
                    return {
                        "matched": True,
                        "method": "title_norm_substring",
                        "matched_value": clean_title(target_title),
                        "start": start,
                        "end": end,
                        "snippet": chunk,
                    }
            return {
                "matched": True,
                "method": "title_norm_substring",
                "matched_value": clean_title(target_title),
                "start": 0,
                "end": 0,
                "snippet": snippet_around(ref_text, 0, min(200, len(ref_text))),
            }

    # 3) title variants and fuzzy matching by entry.
    variants = [normalize_key(v) for v in title_variants(target_title)]
    variants = [v for v in variants if len(v) >= 20]
    for start, end, chunk in entries:
        chunk_norm = normalize_key(chunk)
        for v in variants:
            if v and v in chunk_norm:
                return {
                    "matched": True,
                    "method": "title_variant_substring",
                    "matched_value": clean_title(target_title),
                    "start": start,
                    "end": end,
                    "snippet": chunk,
                }
        # Fuzzy fallback for full title only, requiring high similarity.
        if target_norm and len(target_norm) >= 30:
            ratio = SequenceMatcher(None, target_norm, chunk_norm).ratio()
            if ratio >= 0.72:
                return {
                    "matched": True,
                    "method": f"title_fuzzy_{ratio:.3f}",
                    "matched_value": clean_title(target_title),
                    "start": start,
                    "end": end,
                    "snippet": chunk,
                }
    return None


def add_unique_record(records: List[Dict[str, Any]], seen: set, record: Dict[str, Any]) -> None:
    rid = record.get("record_id")
    if rid and rid not in seen:
        seen.add(rid)
        records.append(record)



def build_paper_records(passages_path: str = DEFAULT_PASSAGES_PATH, output_dir: str = DEFAULT_OUTPUT_DIR) -> Tuple[str, str]:
    """Build unified paper records from metadata/body/reference passages.

    Paper-specific extraction is deterministic: reference passages are used to create
    [paper][paper][cites: target] and reverse [target][paper][cited-by: source] records.
    Body text is only indexed as a coarse `content` aspect.
    """
    passages = load_jsonl(passages_path)
    os.makedirs(output_dir, exist_ok=True)
    records_path = os.path.join(output_dir, "records.jsonl")
    legacy_records_path = os.path.join(output_dir, "paper_entity_structure_records.jsonl")
    index_path = os.path.join(output_dir, "index.json")
    legacy_index_path = os.path.join(output_dir, "paper_entity_structure_index.json")
    metadata_path = os.path.join(output_dir, "metadata.json")

    for p in passages:
        p["source_title"] = display_title(p.get("source_title", p.get("clean_title", "")))
        p["clean_title"] = clean_title(p.get("source_title", ""))
        p["arxiv_id"] = normalize_arxiv_id(p.get("arxiv_id", "")) or normalize_arxiv_id(p.get("doc_id", ""))

    # Use one canonical metadata passage per paper for properties/target aliases.
    canonical_by_id: Dict[str, Dict[str, Any]] = {}
    references_by_id: Dict[str, Dict[str, Any]] = {}
    for p in passages:
        pid = normalize_arxiv_id(p.get("arxiv_id", "")) or normalize_space(p.get("doc_id", ""))
        if not pid:
            continue
        if p.get("passage_type") == "paper_metadata" and pid not in canonical_by_id:
            canonical_by_id[pid] = p
        if p.get("passage_type") == "paper_references" and pid not in references_by_id:
            references_by_id[pid] = p
    for p in passages:
        pid = normalize_arxiv_id(p.get("arxiv_id", "")) or normalize_space(p.get("doc_id", ""))
        canonical_by_id.setdefault(pid, p)

    records: List[Dict[str, Any]] = []
    seen_records = set()
    relation_matches: List[Dict[str, Any]] = []

    for p in tqdm(passages, desc="Building paper property/content records", unit="passage"):
        title = display_title(p.get("source_title", ""))
        # Attach basic properties mainly to metadata passage to reduce duplicates.
        if p.get("passage_type") == "paper_metadata":
            if title:
                add_unique_record(records, seen_records, base_record(p, "property", "title", title, evidence_snippet=title, match_method="metadata"))
            if p.get("arxiv_id"):
                add_unique_record(records, seen_records, base_record(p, "property", "arxiv_id", p.get("arxiv_id", ""), evidence_snippet=p.get("arxiv_id", ""), match_method="metadata"))
            if p.get("doc_id"):
                add_unique_record(records, seen_records, base_record(p, "property", "filename", p.get("doc_id", ""), evidence_snippet=p.get("doc_id", ""), match_method="metadata"))
                add_unique_record(records, seen_records, base_record(p, "property", "filename_stem", os.path.splitext(str(p.get("doc_id", "")))[0], evidence_snippet=p.get("doc_id", ""), match_method="metadata"))
            for author in p.get("authors", []) or []:
                add_unique_record(records, seen_records, base_record(p, "property", "author", author, evidence_snippet=p.get("metadata_text", "")[:800], match_method="metadata"))
            for contact in p.get("contacts", []) or []:
                add_unique_record(records, seen_records, base_record(p, "property", "contact", contact, evidence_snippet=p.get("metadata_text", "")[:800], match_method="metadata"))
            value = normalize_space(p.get("metadata_text", ""))[:1200] or "paper metadata"
            add_unique_record(records, seen_records, base_record(p, "aspect", "metadata", value, evidence_snippet=value, match_method="metadata_passage"))

        elif p.get("passage_type") == "paper_body_content":
            body = normalize_space(p.get("paragraph_text", p.get("text", "")))
            add_unique_record(records, seen_records, base_record(p, "aspect", "content", body[:1800] or "paper body content", evidence_snippet=body[:1200], match_method="body_content"))

        elif p.get("passage_type") == "paper_references":
            ref_value = normalize_space(p.get("references_text", p.get("reference", "")))[:1800] or "references"
            add_unique_record(records, seen_records, base_record(p, "aspect", "references", ref_value, evidence_snippet=ref_value[:1200], match_method="references_section"))

    # Build citation relations only from reference passages and only between canonical papers.
    reference_sources = list(references_by_id.values())
    target_passages = list(canonical_by_id.values())
    for source in tqdm(reference_sources, desc="Extracting paper citation relations", unit="source"):
        source_id = normalize_arxiv_id(source.get("arxiv_id", "")) or source.get("doc_id", "")
        source_title = display_title(source.get("source_title", ""))
        ref_text = source.get("references_text", source.get("reference", ""))
        if not ref_text:
            continue
        for target in target_passages:
            target_id = normalize_arxiv_id(target.get("arxiv_id", "")) or target.get("doc_id", "")
            if not source_id or not target_id or source_id == target_id:
                continue
            match = find_candidate_in_references(ref_text, target)
            if not match:
                continue
            target_title = display_title(target.get("source_title", ""))
            target_aliases = build_aliases(target)
            source_aliases = build_aliases(source)
            snippet = match.get("snippet", "")
            method = str(match.get("method", ""))

            cites_record = base_record(
                source,
                association_kind="relation",
                association_name="cites",
                association_value=target_title,
                evidence_snippet=snippet,
                match_method=method,
                value_entity_id=target_id,
                value_title=target_title,
                value_aliases=target_aliases,
            )
            add_unique_record(records, seen_records, cites_record)

            reverse = {
                **base_record(
                    source,
                    association_kind="relation",
                    association_name="cited-by",
                    association_value=source_title,
                    evidence_snippet=snippet,
                    match_method=method,
                    value_entity_id=source_id,
                    value_title=source_title,
                    value_aliases=source_aliases,
                ),
                "entity_id": target_id,
                "entity": target_title,
                "entity_names": target_aliases,
                "entity_title": target_title,
                "entity_clean_title": clean_title(target_title),
                "entity_aliases": target_aliases,
                "entity_norms": [normalize_key(x) for x in target_aliases if normalize_key(x)],
                "index_key": f"[{target_title}][paper][cited-by: {source_title}]",
            }
            reverse["record_id"] = make_record_id(target_id, "cited-by", source_title, source.get("passage_id", ""), source_id)
            add_unique_record(records, seen_records, reverse)
            relation_matches.append({
                "source": source_title,
                "target": target_title,
                "source_id": source_id,
                "target_id": target_id,
                "method": method,
                "source_passage_id": source.get("passage_id"),
                "snippet": snippet[:300],
            })

    index: Dict[str, List[str]] = {}
    for r in records:
        index.setdefault(r.get("index_key", ""), []).append(r.get("record_id", ""))

    write_jsonl(records_path, records)
    write_jsonl(legacy_records_path, records)
    with open(index_path, "w", encoding="utf-8") as f:
        json.dump(index, f, ensure_ascii=False, indent=2)
    with open(legacy_index_path, "w", encoding="utf-8") as f:
        json.dump(index, f, ensure_ascii=False, indent=2)
    with open(metadata_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "dataset_type": "paper",
                "passages_path": passages_path,
                "num_passages": len(passages),
                "num_records": len(records),
                "num_relation_matches": len(relation_matches),
                "relation_match_examples": relation_matches[:20],
                "index_structure": "[paper][paper][title/arxiv/content/references/cites/cited-by] -> passage_id",
            },
            f,
            ensure_ascii=False,
            indent=2,
        )
    print(f"Input passages: {len(passages)}")
    print(f"Paper records: {len(records)}")
    print(f"Relation matches: {len(relation_matches)}")
    print(f"Records: {records_path}")
    print(f"Compatibility copy: {legacy_records_path}")
    print(f"Index: {index_path}")
    return records_path, index_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Build unified paper EnSI-RAG records from metadata/body/reference passages.")
    parser.add_argument("--passages_path", type=str, default=DEFAULT_PASSAGES_PATH)
    parser.add_argument("--output_dir", type=str, default=DEFAULT_OUTPUT_DIR)
    args = parser.parse_args()
    build_paper_records(passages_path=args.passages_path, output_dir=args.output_dir)


if __name__ == "__main__":
    main()
