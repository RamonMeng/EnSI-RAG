from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import time
from typing import Any, Dict, List, Optional, Tuple

from tqdm import tqdm

try:
    from openai import OpenAI
except ImportError:
    OpenAI = None  # type: ignore


DEFAULT_LOONG_PATH = "../data/loong.jsonl"
DEFAULT_DOC_DIR = "../data/doc/paper"
DEFAULT_OUTPUT_DIR = "data/loong_paper"
SUPPORTED_PAPER_EXTS = (".md", ".txt")
DEFAULT_BASE_URL = "http://localhost:8000/v1"
DEFAULT_API_KEY = "token-not-needed-for-vllm"
DEFAULT_LLM_MODEL = "qwen3.5-122B-A10B"


def normalize_space(text: Any) -> str:
    if text is None:
        return ""
    return " ".join(str(text).replace("\u00a0", " ").strip().split())


def normalize_key(text: Any) -> str:
    text = normalize_space(text).lower()
    text = text.replace("&", " and ")
    text = re.sub(r"[^a-z0-9]+", " ", text)
    return " ".join(text.split())


def make_hash(text: str, length: int = 12) -> str:
    return hashlib.md5(text.encode("utf-8")).hexdigest()[:length]


def load_jsonl(path: str) -> List[Dict[str, Any]]:
    """Load JSONL robustly.

    Some local Loong copies may contain a small number of malformed rows. For a
    range-limited preprocessing run, one malformed unrelated row should not stop
    the whole pipeline. The skipped line numbers are printed for later repair.
    """
    rows: List[Dict[str, Any]] = []
    bad_rows: List[Dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as f:
        for line_id, line in enumerate(f, start=1):
            raw = line.rstrip("\n")
            line = raw.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError as exc:
                bad_rows.append({"line_id": line_id, "error": str(exc), "preview": line[:240]})
                continue
            if isinstance(obj, dict):
                rows.append(obj)
    if bad_rows:
        print(f"Warning: skipped {len(bad_rows)} malformed JSONL rows while reading {path}.")
        for bad in bad_rows[:5]:
            print(f"  bad line {bad['line_id']}: {bad['error']} | preview={bad['preview']!r}")
        if len(bad_rows) > 5:
            print(f"  ... {len(bad_rows) - 5} more malformed rows skipped")
    return rows


def write_jsonl(path: str, records: List[Dict[str, Any]]) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def read_text_file(path: str) -> str:
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        return f.read()


def clean_markdown_title(title: Any) -> str:
    title = normalize_space(title)
    title = re.sub(r"^#+\s*", "", title).strip()
    title = re.sub(r"\s+", " ", title).strip()
    return title


def canonical_display_title(title: str) -> str:
    title = clean_markdown_title(title)
    return f"# {title}" if title else ""


def strip_arxiv_version(arxiv_id: str) -> str:
    return re.sub(r"v\d+$", "", normalize_space(arxiv_id), flags=re.I)


def extract_arxiv_id_from_name(name: str) -> str:
    base = os.path.basename(name)
    stem = os.path.splitext(base)[0]
    match = re.search(r"(\d{4}\.\d{4,5})(?:v\d+)?", stem, flags=re.I)
    if match:
        return match.group(1)
    return stem


def list_paper_doc_files(doc_dir: str) -> List[str]:
    if not os.path.isdir(doc_dir):
        raise FileNotFoundError(f"Paper doc_dir does not exist: {doc_dir}")
    paths: List[str] = []
    for root, _, files in os.walk(doc_dir):
        for filename in files:
            if filename.lower().endswith(SUPPORTED_PAPER_EXTS):
                paths.append(os.path.join(root, filename))
    paths.sort()
    return paths


def build_doc_file_index(doc_dir: str) -> Dict[str, Any]:
    file_infos: List[Dict[str, Any]] = []
    by_base: Dict[str, List[str]] = {}
    by_stem: Dict[str, List[str]] = {}
    by_arxiv: Dict[str, List[str]] = {}
    for path in list_paper_doc_files(doc_dir):
        base = os.path.basename(path)
        stem = os.path.splitext(base)[0]
        arxiv_id = extract_arxiv_id_from_name(base)
        info = {
            "path": path,
            "base": base,
            "stem": stem,
            "base_key": normalize_key(base),
            "stem_key": normalize_key(stem),
            "arxiv_id": strip_arxiv_version(arxiv_id),
        }
        file_infos.append(info)
        by_base.setdefault(normalize_key(base), []).append(path)
        by_stem.setdefault(normalize_key(stem), []).append(path)
        if info["arxiv_id"]:
            by_arxiv.setdefault(info["arxiv_id"], []).append(path)
    return {"files": file_infos, "by_base": by_base, "by_stem": by_stem, "by_arxiv": by_arxiv}


def unique_paths(paths: List[str]) -> List[str]:
    out: List[str] = []
    seen = set()
    for path in paths:
        key = os.path.abspath(path)
        if key not in seen:
            seen.add(key)
            out.append(path)
    return out


def resolve_doc_path(doc_dir: str, doc_name: str, doc_file_index: Optional[Dict[str, Any]] = None) -> Optional[str]:
    doc_name = normalize_space(doc_name)
    if not doc_name:
        return None

    raw = os.path.join(doc_dir, doc_name)
    candidates = [raw]
    root, ext = os.path.splitext(raw)
    if ext.lower() not in SUPPORTED_PAPER_EXTS:
        for candidate_ext in SUPPORTED_PAPER_EXTS:
            candidates.append(raw + candidate_ext)
    for path in candidates:
        if os.path.exists(path) and os.path.isfile(path):
            return path

    if doc_file_index is None:
        doc_file_index = build_doc_file_index(doc_dir)

    base = os.path.basename(doc_name)
    stem = os.path.splitext(base)[0]
    arxiv_id = strip_arxiv_version(extract_arxiv_id_from_name(base))

    matches: List[str] = []
    matches.extend(doc_file_index.get("by_base", {}).get(normalize_key(base), []))
    matches.extend(doc_file_index.get("by_stem", {}).get(normalize_key(stem), []))
    if arxiv_id:
        matches.extend(doc_file_index.get("by_arxiv", {}).get(arxiv_id, []))
    matches = unique_paths(matches)
    if matches:
        return matches[0]

    # Fallback: weak filename containment. This is only for unusual local filenames.
    q = normalize_key(stem)
    if q:
        contains = []
        for info in doc_file_index.get("files", []):
            if q in info.get("stem_key", "") or info.get("stem_key", "") in q:
                contains.append(info["path"])
        contains = unique_paths(contains)
        if contains:
            return contains[0]
    return None


def select_paper_english_queries(
    loong_path: str,
    start_paper_query: int = 0,
    limit_paper_queries: Optional[int] = None,
) -> List[Dict[str, Any]]:
    rows = load_jsonl(loong_path)
    selected: List[Dict[str, Any]] = []
    paper_seen = 0
    for source_row_index, row in enumerate(rows):
        if normalize_key(row.get("type", "")) != "paper":
            continue
        if normalize_key(row.get("language", "")) != "en":
            continue
        if paper_seen < start_paper_query:
            paper_seen += 1
            continue
        if limit_paper_queries is not None and len(selected) >= limit_paper_queries:
            break
        rec = dict(row)
        rec["source_row_index"] = source_row_index
        rec["paper_query_index"] = paper_seen
        rec["selected_query_index"] = len(selected)
        selected.append(rec)
        paper_seen += 1
    return selected


def extract_title(text: str) -> Tuple[str, Dict[str, Any]]:
    lines = text.splitlines()
    for i, line in enumerate(lines[:80]):
        stripped = normalize_space(line)
        if not stripped:
            continue
        if re.match(r"^#{1,3}\s+", stripped) and not re.search(r"abstract|introduction|references|contents", stripped, re.I):
            title = canonical_display_title(stripped)
            return title, {"method": "markdown_heading", "line_index": i, "raw": stripped}
    # Fallback: first non-empty line that is not an obvious section heading.
    for i, line in enumerate(lines[:80]):
        stripped = normalize_space(line)
        if not stripped:
            continue
        if not re.search(r"abstract|introduction|references|contents", stripped, re.I):
            return canonical_display_title(stripped), {"method": "first_nonempty", "line_index": i, "raw": stripped}
    return "", {"method": "not_found"}


def find_title_end_char(text: str, title_info: Dict[str, Any]) -> int:
    raw = title_info.get("raw", "")
    if not raw:
        return 0
    pos = text.find(raw)
    if pos < 0:
        # The raw line may be normalized; use first line fallback.
        first_line = text.splitlines()[0] if text.splitlines() else ""
        return len(first_line)
    return pos + len(raw)


def find_abstract_start(text: str) -> int:
    patterns = [
        r"(?im)^\s*#{1,6}\s*abstract\b.*$",
        r"(?im)^\s*abstract\s*$",
        r"(?im)^\s*####\s*Abstract\b.*$",
    ]
    starts = []
    for pat in patterns:
        m = re.search(pat, text)
        if m:
            starts.append(m.start())
    return min(starts) if starts else min(len(text), 5000)


def html_to_text(text: str) -> str:
    text = re.sub(r"<br\s*/?>", "\n", text, flags=re.I)
    text = re.sub(r"<[^>]+>", " ", text)
    text = text.replace("\\{", "{").replace("\\}", "}")
    return text


def expand_braced_emails(text: str) -> List[str]:
    emails: List[str] = []
    # Example: {thw28,mg436}@cam.ac.uk
    for m in re.finditer(r"\{([^{}@]+)\}@([A-Za-z0-9_.\-]+\.[A-Za-z]{2,})", text):
        domain = m.group(2)
        for local in re.split(r"\s*,\s*", m.group(1)):
            local = local.strip()
            if local:
                emails.append(f"{local}@{domain}")
    for m in re.finditer(r"[A-Za-z0-9_.+\-]+@[A-Za-z0-9_.\-]+\.[A-Za-z]{2,}", text):
        emails.append(m.group(0))
    out: List[str] = []
    seen = set()
    for e in emails:
        k = e.lower()
        if k not in seen:
            seen.add(k)
            out.append(e)
    return out


def split_author_names(line: str) -> List[str]:
    line = html_to_text(line)
    line = re.sub(r"\\[A-Za-z]+", " ", line)
    line = re.sub(r"\$.*?\$", " ", line)
    line = re.sub(r"\{[^{}]*@[^{}]*\}", " ", line)
    line = re.sub(r"[A-Za-z0-9_.+\-]+@[A-Za-z0-9_.\-]+\.[A-Za-z]{2,}", " ", line)
    line = re.sub(r"\([^)]*\)", " ", line)
    line = re.sub(r"\[[^]]*\]", " ", line)
    line = re.sub(r"\b(and|&amp;)\b", ",", line, flags=re.I)
    line = line.replace("&", ",")
    parts = [normalize_space(x).strip(" ,;*†‡0123456789") for x in re.split(r",|;|\n", line)]
    bad_words = re.compile(r"\b(university|institute|department|laboratory|lab|school|college|academy|center|centre|street|road|email|abstract|arxiv|workshop|conference)\b", re.I)
    names: List[str] = []
    for p in parts:
        if len(p) < 2:
            continue
        if bad_words.search(p):
            continue
        if not re.search(r"[A-Za-z]", p):
            continue
        # Avoid single initials/noisy fragments.
        if len(p.split()) == 1 and len(p) <= 2:
            continue
        names.append(p)
    # Deduplicate while preserving order.
    out: List[str] = []
    seen = set()
    for n in names:
        k = normalize_key(n)
        if k and k not in seen:
            seen.add(k)
            out.append(n)
    return out


def extract_metadata(text: str, title_info: Dict[str, Any]) -> Dict[str, Any]:
    title_end = find_title_end_char(text, title_info)
    abstract_start = find_abstract_start(text)
    if abstract_start <= title_end:
        metadata_text = text[title_end:min(len(text), title_end + 2500)]
    else:
        metadata_text = text[title_end:abstract_start]
    metadata_text_clean = html_to_text(metadata_text)
    lines = [normalize_space(x) for x in metadata_text_clean.splitlines() if normalize_space(x)]

    authors: List[str] = []
    # Most Loong paper md files place authors in the first one or two non-empty
    # metadata lines after the title. We collect candidate names until affiliation/contact lines begin.
    for line in lines[:8]:
        if re.search(r"@|university|institute|department|laboratory|school|college|academy|street|avenue|road|abstract", line, re.I):
            if authors:
                break
            continue
        line_authors = split_author_names(line)
        if line_authors:
            authors.extend(line_authors)
        if len(authors) >= 20:
            break
    # Deduplicate authors.
    dedup_authors: List[str] = []
    seen_authors = set()
    for author in authors:
        key = normalize_key(author)
        if key and key not in seen_authors:
            seen_authors.add(key)
            dedup_authors.append(author)

    contacts = expand_braced_emails(metadata_text)
    return {
        "metadata_text": normalize_space(metadata_text_clean),
        "authors": dedup_authors,
        "contacts": contacts,
        "metadata_start_char": title_end,
        "metadata_end_char": abstract_start,
    }


def find_references_section(text: str) -> Tuple[str, Dict[str, Any]]:
    """Extract the original References/Bibliography section.

    This is a deterministic first-pass extractor. It deliberately keeps the
    returned text close to the original markdown. If it fails, the optional LLM
    fallback below can identify the bibliography boundaries from the tail of the
    paper.
    """
    if not text:
        return "", {"found": False, "method": "empty_text"}

    heading_patterns = [
        # Markdown heading: ## REFERENCES, ### Bibliography, ## 7 References
        r"(?im)^\s*#{1,6}\s*(?:\d+(?:\.\d+)*\s+)?(references|bibliography)\b[^\n]*$",
        # Plain heading: References, 7 References, REFERENCES AND NOTES
        r"(?im)^\s*(?:\d+(?:\.\d+)*\s+)?(references|bibliography)\b[^\n]*$",
        # LaTeX style headings occasionally survive markdown conversion.
        r"(?im)^\s*\\(?:section|subsection|subsubsection)\*?\{[^{}]*(references|bibliography)[^{}]*\}\s*$",
        # Bold markdown heading: **References**
        r"(?im)^\s*\*{1,2}\s*(?:\d+(?:\.\d+)*\s+)?(references|bibliography)\s*\*{1,2}\s*$",
    ]
    matches: List[re.Match[str]] = []
    for pat in heading_patterns:
        matches.extend(list(re.finditer(pat, text)))

    if matches:
        # Choose the last heading. Bibliographies normally occur near the end;
        # this avoids treating Related Work phrases as the real references.
        m = sorted(matches, key=lambda x: x.start())[-1]
        start = m.start()
        next_heading_re = re.compile(
            r"(?im)^\s*(?:#{1,6}\s+|\\(?:section|subsection|subsubsection)\*?\{|\d+(?:\.\d+)*\s+)"
            r"(appendix|acknowledg|supplement|author contribution|declaration|ethics|funding|limitations)\b.*$"
        )
        next_m = next_heading_re.search(text, pos=m.end())
        end = next_m.start() if next_m else len(text)
        ref_text = text[start:end].strip()
        if len(ref_text) >= 20:
            return ref_text, {
                "found": True,
                "method": "deterministic_heading",
                "start_char": start,
                "end_char": end,
                "num_chars": len(ref_text),
            }

    # Fallback: dense numbered reference block near the end. This catches cases
    # where the heading was lost during PDF/markdown conversion.
    tail_start = max(0, int(len(text) * 0.45))
    tail = text[tail_start:]
    entry_re = re.compile(r"(?m)^\s*(?:\[\d+\]|\d+\.)\s+.{20,}")
    entries = list(entry_re.finditer(tail))
    if len(entries) >= 3:
        start = tail_start + entries[0].start()
        end = len(text)
        footnote_re = re.compile(r"(?im)^\s*\[\^[^\]]+\]:")
        foot = footnote_re.search(text, pos=start)
        if foot:
            end = foot.start()
        ref_text = text[start:end].strip()
        return ref_text, {
            "found": True,
            "method": "deterministic_numbered_block",
            "start_char": start,
            "end_char": end,
            "num_chars": len(ref_text),
            "num_detected_entries": len(entries),
        }

    return "", {"found": False, "method": "not_found"}


LLM_REFERENCE_SYSTEM_PROMPT = """You identify bibliography/reference sections in parsed academic papers.
Return JSON only. Do not explain. Do not use markdown.
"""


def strip_code_fences(text: str) -> str:
    text = (text or "").strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?", "", text).strip()
        text = re.sub(r"```$", "", text).strip()
    return text


def safe_parse_json(text: str) -> Any:
    text = strip_code_fences(text)
    try:
        return json.loads(text)
    except Exception:
        pass
    start_candidates = [i for i in [text.find("{"), text.find("[")] if i >= 0]
    if not start_candidates:
        return None
    start = min(start_candidates)
    close = "}" if text[start] == "{" else "]"
    end = text.rfind(close)
    if end <= start:
        return None
    try:
        return json.loads(text[start:end + 1])
    except Exception:
        return None


def call_llm_json(
    client: OpenAI,
    model: str,
    system_prompt: str,
    user_prompt: str,
    temperature: float = 0.0,
    max_tokens: int = 512,
    retries: int = 3,
    sleep_seconds: float = 1.0,
    disable_thinking: bool = False,
) -> Any:
    last_error = None
    for attempt in range(retries):
        try:
            extra_body = {}
            if disable_thinking:
                extra_body = {"chat_template_kwargs": {"enable_thinking": False}}
            resp = client.chat.completions.create(
                model=model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                temperature=temperature,
                max_tokens=max_tokens,
                extra_body=extra_body,
            )
            content = resp.choices[0].message.content or ""
            content = re.sub(r"<think>.*?</think>", "", content, flags=re.DOTALL).strip()
            parsed = safe_parse_json(content)
            if parsed is not None:
                return parsed
            last_error = f"Could not parse JSON from: {content[:200]!r}"
        except Exception as exc:
            last_error = str(exc)
        time.sleep(sleep_seconds * (attempt + 1))
    return {"found": False, "error": last_error}


def llm_find_references_section(
    text: str,
    client: OpenAI,
    model: str,
    temperature: float = 0.0,
    retries: int = 3,
    sleep_seconds: float = 1.0,
    disable_thinking: bool = False,
    tail_chars: int = 65000,
) -> Tuple[str, Dict[str, Any]]:
    """Use an LLM to identify reference-section boundaries, then slice original text.

    The model never rewrites the bibliography. It only returns exact short anchor
    strings. The code then extracts the bibliography from the original paper text.
    """
    if not text:
        return "", {"found": False, "method": "llm_empty_text"}
    tail_start = max(0, len(text) - tail_chars)
    tail = text[tail_start:]
    user_prompt = f"""Find the bibliography/references section in the following parsed academic paper tail.
Return ONLY a JSON object with this schema:
{{
  "found": true/false,
  "start_quote": "an exact substring copied from the first 80-200 characters of the references section",
  "end_quote": "an exact substring copied from the last 80-200 characters of the references section"
}}

Rules:
- The references section is the bibliography at the end of the paper, not citations in Related Work.
- Do not paraphrase. start_quote and end_quote must be exact substrings from the input.
- If there is no references/bibliography section, return {{"found": false, "start_quote": "", "end_quote": ""}}.

PAPER TAIL START
{tail}
PAPER TAIL END
"""
    parsed = call_llm_json(
        client=client,
        model=model,
        system_prompt=LLM_REFERENCE_SYSTEM_PROMPT,
        user_prompt=user_prompt,
        temperature=temperature,
        max_tokens=512,
        retries=retries,
        sleep_seconds=sleep_seconds,
        disable_thinking=disable_thinking,
    )
    info: Dict[str, Any] = {"found": False, "method": "llm_boundary", "raw_llm_output": parsed}
    if not isinstance(parsed, dict) or not parsed.get("found"):
        info["method"] = "llm_not_found"
        return "", info
    start_quote = normalize_space(parsed.get("start_quote", ""))
    end_quote = normalize_space(parsed.get("end_quote", ""))
    if not start_quote:
        info["method"] = "llm_missing_start_quote"
        return "", info

    # Match quotes flexibly after normalizing whitespace, but slice original text.
    norm_tail = normalize_space(tail)
    norm_start = start_quote
    norm_end = end_quote

    # Build a mapping from normalized character positions back to original tail offsets.
    norm_chars: List[str] = []
    norm_to_orig: List[int] = []
    prev_space = True
    for i, ch in enumerate(tail):
        if ch.isspace() or ch == "\u00a0":
            if not prev_space:
                norm_chars.append(" ")
                norm_to_orig.append(i)
                prev_space = True
        else:
            norm_chars.append(ch)
            norm_to_orig.append(i)
            prev_space = False
    norm_tail_mapped = "".join(norm_chars).strip()
    # If stripping removed leading space, keep simple search usable.
    start_pos = norm_tail_mapped.find(norm_start)
    if start_pos < 0:
        info["method"] = "llm_start_quote_not_found"
        info["start_quote"] = start_quote
        return "", info
    orig_start = tail_start + norm_to_orig[start_pos]

    if norm_end:
        end_pos = norm_tail_mapped.rfind(norm_end)
        if end_pos >= start_pos:
            mapped_end_idx = min(len(norm_to_orig) - 1, end_pos + len(norm_end) - 1)
            orig_end = tail_start + norm_to_orig[mapped_end_idx] + 1
        else:
            orig_end = len(text)
    else:
        orig_end = len(text)

    ref_text = text[orig_start:orig_end].strip()
    if len(ref_text) < 20:
        info["method"] = "llm_slice_too_short"
        return "", info
    info.update({
        "found": True,
        "method": "llm_boundary",
        "start_char": orig_start,
        "end_char": orig_end,
        "num_chars": len(ref_text),
        "start_quote": start_quote,
        "end_quote": end_quote,
    })
    return ref_text, info



def build_passages_for_paper_file(
    path: str,
    requested_doc_name: str,
    llm_client: Optional[OpenAI] = None,
    llm_model: str = DEFAULT_LLM_MODEL,
    llm_temperature: float = 0.0,
    llm_retries: int = 3,
    llm_sleep_seconds: float = 1.0,
    disable_thinking: bool = False,
) -> List[Dict[str, Any]]:
    """Build meeting-update paper passages.

    Policy:
    - one passage is the complete References/Bibliography section;
    - the non-reference body is kept as one coarse content passage;
    - metadata is kept as a small auxiliary passage;
    - citation extraction remains deterministic in the record builder.
    """
    text = read_text_file(path)
    doc_id = os.path.basename(path)
    arxiv_id = strip_arxiv_version(extract_arxiv_id_from_name(doc_id))
    title, title_info = extract_title(text)
    clean_title = clean_markdown_title(title)
    metadata = extract_metadata(text, title_info)
    references_text, reference_info = find_references_section(text)
    if not references_text and llm_client is not None:
        references_text, reference_info = llm_find_references_section(
            text=text,
            client=llm_client,
            model=llm_model,
            temperature=llm_temperature,
            retries=llm_retries,
            sleep_seconds=llm_sleep_seconds,
            disable_thinking=disable_thinking,
        )

    ref_start = reference_info.get("start_char") if isinstance(reference_info, dict) else None
    if isinstance(ref_start, int) and ref_start > 0:
        body_text = text[:ref_start].strip()
    else:
        body_text = text.replace(references_text, "", 1).strip() if references_text else text.strip()

    pid_base = arxiv_id or make_hash(doc_id)
    common = {
        "doc_id": doc_id,
        "requested_doc_name": requested_doc_name,
        "source_file": path,
        "arxiv_id": arxiv_id,
        "source_title": title,
        "clean_title": clean_title,
        "entity_type": "paper",
        "dataset_type": "paper",
        "authors": metadata.get("authors", []),
        "contacts": metadata.get("contacts", []),
        "metadata_text": metadata.get("metadata_text", ""),
        "reference_extraction": reference_info,
        "title_extraction": title_info,
        "source_query_indices": [],
        "source_row_indices": [],
    }

    passages: List[Dict[str, Any]] = []

    meta_blocks = [f"TITLE: {title}", f"ARXIV_ID: {arxiv_id}"]
    if metadata.get("authors"):
        meta_blocks.append("AUTHORS: " + "; ".join(metadata["authors"]))
    if metadata.get("contacts"):
        meta_blocks.append("CONTACTS: " + "; ".join(metadata["contacts"]))
    if metadata.get("metadata_text"):
        meta_blocks.append("METADATA_TEXT:\n" + metadata["metadata_text"])
    passages.append({
        **common,
        "passage_id": f"paper_{pid_base}_meta",
        "passage_type": "paper_metadata",
        "text": "\n\n".join(meta_blocks).strip(),
    })

    passages.append({
        **common,
        "passage_id": f"paper_{pid_base}_body",
        "passage_type": "paper_body_content",
        "section_title": "body",
        "paragraph_text": body_text,
        "text": "\n\n".join([f"TITLE: {title}", f"ARXIV_ID: {arxiv_id}", "CONTENT:\n" + body_text]).strip(),
    })

    passages.append({
        **common,
        "passage_id": f"paper_{pid_base}_refs",
        "passage_type": "paper_references",
        "reference": references_text,
        "references_text": references_text,
        "reference_num_chars": len(references_text),
        "text": "\n\n".join([f"TITLE: {title}", f"ARXIV_ID: {arxiv_id}", "REFERENCES:\n" + (references_text or "")]).strip(),
    })
    return passages


def build_loong_paper_passages(
    loong_path: str = DEFAULT_LOONG_PATH,
    doc_dir: str = DEFAULT_DOC_DIR,
    output_dir: str = DEFAULT_OUTPUT_DIR,
    start_paper_query: int = 0,
    limit_paper_queries: Optional[int] = None,
    use_llm_reference_extraction: bool = False,
    base_url: str = DEFAULT_BASE_URL,
    api_key: str = DEFAULT_API_KEY,
    llm_model: str = DEFAULT_LLM_MODEL,
    llm_temperature: float = 0.0,
    retries: int = 3,
    sleep_seconds: float = 1.0,
    disable_thinking: bool = False,
) -> Tuple[str, str, str]:
    os.makedirs(output_dir, exist_ok=True)
    passages_path = os.path.join(output_dir, "passages.jsonl")
    query_map_path = os.path.join(output_dir, "query_passage_map.jsonl")
    metadata_path = os.path.join(output_dir, "doc_metadata.jsonl")

    llm_client = None
    if use_llm_reference_extraction:
        if OpenAI is None:
            raise ImportError("openai is required for --use_llm_reference_extraction")
        llm_client = OpenAI(base_url=base_url, api_key=api_key)

    selected_queries = select_paper_english_queries(
        loong_path=loong_path,
        start_paper_query=start_paper_query,
        limit_paper_queries=limit_paper_queries,
    )
    doc_file_index = build_doc_file_index(doc_dir)

    doc_to_path: Dict[str, str] = {}
    missing_docs: Dict[str, List[int]] = {}
    query_maps: List[Dict[str, Any]] = []
    path_to_passage_ids: Dict[str, List[str]] = {}

    for q in selected_queries:
        docs = q.get("doc", [])
        if isinstance(docs, str):
            docs = [docs]
        resolved: List[Dict[str, Any]] = []
        passage_ids: List[str] = []
        for doc_name in docs if isinstance(docs, list) else []:
            path = resolve_doc_path(doc_dir, str(doc_name), doc_file_index)
            if path is None:
                missing_docs.setdefault(str(doc_name), []).append(q.get("selected_query_index", -1))
                resolved.append({"doc": doc_name, "resolved_path": None, "status": "missing"})
                continue
            doc_to_path[str(doc_name)] = path
            arxiv_id = strip_arxiv_version(extract_arxiv_id_from_name(os.path.basename(path)))
            pid_base = arxiv_id or make_hash(os.path.basename(path))
            pids = [f"paper_{pid_base}_meta", f"paper_{pid_base}_body", f"paper_{pid_base}_refs"]
            path_to_passage_ids[path] = pids
            passage_ids.extend(pids)
            resolved.append({"doc": doc_name, "resolved_path": path, "passage_ids": pids, "status": "ok"})
        qmap = {
            "selected_query_index": q.get("selected_query_index"),
            "paper_query_index": q.get("paper_query_index"),
            "source_row_index": q.get("source_row_index"),
            "id": q.get("id"),
            "query_id": q.get("id"),
            "question": q.get("question", ""),
            "instruction": q.get("instruction", ""),
            "doc": docs,
            "resolved_docs": resolved,
            "passage_ids": passage_ids,
            "gold_answer": q.get("answer"),
            "answer": q.get("answer"),
            "row": q,
        }
        query_maps.append(qmap)

    requested_names_by_path: Dict[str, List[str]] = {}
    for requested_doc, path in doc_to_path.items():
        requested_names_by_path.setdefault(path, []).append(requested_doc)

    all_passages: List[Dict[str, Any]] = []
    for path, names in tqdm(requested_names_by_path.items(), desc="Building paper passages", unit="paper"):
        all_passages.extend(build_passages_for_paper_file(
            path,
            names[0],
            llm_client=llm_client,
            llm_model=llm_model,
            llm_temperature=llm_temperature,
            llm_retries=retries,
            llm_sleep_seconds=sleep_seconds,
            disable_thinking=disable_thinking,
        ))

    passage_by_id = {p["passage_id"]: p for p in all_passages}
    for qmap in query_maps:
        for pid in qmap.get("passage_ids", []):
            if pid in passage_by_id:
                passage_by_id[pid].setdefault("source_query_indices", []).append(qmap.get("selected_query_index"))
                passage_by_id[pid].setdefault("source_row_indices", []).append(qmap.get("source_row_index"))

    passages = list(passage_by_id.values())
    passages.sort(key=lambda x: (x.get("doc_id", ""), x.get("passage_type", "")))

    doc_meta = []
    for p in passages:
        if p.get("passage_type") != "paper_references":
            continue
        doc_meta.append({
            "doc_id": p.get("doc_id"),
            "arxiv_id": p.get("arxiv_id"),
            "source_title": p.get("source_title"),
            "source_file": p.get("source_file"),
            "passage_id": p.get("passage_id"),
            "authors": p.get("authors", []),
            "contacts": p.get("contacts", []),
            "reference_extraction": p.get("reference_extraction", {}),
            "reference_num_chars": p.get("reference_num_chars", 0),
            "source_query_indices": p.get("source_query_indices", []),
            "source_row_indices": p.get("source_row_indices", []),
        })

    write_jsonl(passages_path, passages)
    write_jsonl(query_map_path, query_maps)
    write_jsonl(metadata_path, doc_meta)

    print(f"Wrote query map: {query_map_path}")
    print(f"Wrote passages: {passages_path}")
    print(f"Wrote doc metadata: {metadata_path}")
    print(f"Selected paper queries: {len(selected_queries)}")
    print(f"Unique resolved paper docs: {len(requested_names_by_path)}")
    print(f"Passages built: {len(passages)} (metadata + body-content + references per paper)")
    print(f"Missing doc references: {len(missing_docs)}")
    if missing_docs:
        for name, qs in list(missing_docs.items())[:10]:
            print(f"  Missing {name}: selected_query_indices={qs[:10]}")
    return passages_path, query_map_path, metadata_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Build Loong Paper passages: metadata, one body-content passage, and one References passage.")
    parser.add_argument("--loong_path", type=str, default=DEFAULT_LOONG_PATH)
    parser.add_argument("--doc_dir", type=str, default=DEFAULT_DOC_DIR)
    parser.add_argument("--output_dir", type=str, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--start_paper_query", type=int, default=0)
    parser.add_argument("--limit_paper_queries", type=int, default=50)
    parser.add_argument("--use_llm_reference_extraction", action="store_true")
    parser.add_argument("--base_url", type=str, default=DEFAULT_BASE_URL)
    parser.add_argument("--api_key", type=str, default=DEFAULT_API_KEY)
    parser.add_argument("--llm_model", type=str, default=DEFAULT_LLM_MODEL)
    parser.add_argument("--llm_temperature", type=float, default=0.0)
    parser.add_argument("--retries", type=int, default=3)
    parser.add_argument("--sleep_seconds", type=float, default=1.0)
    parser.add_argument("--disable_thinking", action="store_true")
    args = parser.parse_args()
    build_loong_paper_passages(
        loong_path=args.loong_path,
        doc_dir=args.doc_dir,
        output_dir=args.output_dir,
        start_paper_query=args.start_paper_query,
        limit_paper_queries=args.limit_paper_queries,
        use_llm_reference_extraction=args.use_llm_reference_extraction,
        base_url=args.base_url,
        api_key=args.api_key,
        llm_model=args.llm_model,
        llm_temperature=args.llm_temperature,
        retries=args.retries,
        sleep_seconds=args.sleep_seconds,
        disable_thinking=args.disable_thinking,
    )


if __name__ == "__main__":
    main()
