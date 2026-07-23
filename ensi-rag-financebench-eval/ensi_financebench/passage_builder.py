from __future__ import annotations
import argparse
import hashlib
import json
import os
import re
import time
from typing import Any, Dict, List, Optional, Tuple

try:
    from openai import OpenAI
except ImportError:  # Allows passage/record preprocessing without LLM dependencies.
    OpenAI = None  # type: ignore
from tqdm import tqdm


DEFAULT_BASE_URL = "https://api.openai.com/v1"
DEFAULT_API_KEY = ""
DEFAULT_LLM_MODEL = "gpt-4.1"
DEFAULT_LOONG_PATH = "../data/loong.jsonl"
DEFAULT_DOC_DIR = "../data/doc/financial"


ALIAS_SYSTEM_PROMPT = """You are a precise SEC filing company-name alias extractor.

Your job is to identify all names that refer to the registrant/company in this filing.
This includes the exact current registrant name and old/former/predecessor names if the filing says the company changed its name.
Return JSON only. Do not include explanations or markdown.
"""

ALIAS_PROMPT = """Extract the company/registrant names from the filing excerpt below.

Rules:
- Include the exact current registrant name.
- Include former names only if the excerpt explicitly says the company was previously incorporated as, formerly known as, or changed its name from/to that name.
- Do not include subsidiaries, auditors, creditors, customers, officers, locations, or stock tickers unless they are also company names of the registrant.
- Keep names as clean display names, e.g. "Arvana Inc." and "Turinco, Inc.".

Return only this JSON schema:
{
  "company_names": ["name 1", "name 2"]
}

Filing excerpt:
{context}
"""


TABLE_SYSTEM_PROMPT = """You are a precise table locator for financial RAG.

You receive one line-numbered chunk from an SEC filing or financial report. The filing may be a 10-K, 10-Q, annual report, quarterly report, or an exhibit containing financial statements.

Your task is only to identify real financial line-item/value tables in this chunk. Do not answer questions and do not extract answer values.

Rules:
- Return global line numbers exactly as shown in the chunk.
- Keep each table span tight: start at the table title/header and end at the last table row.
- Include balance sheets, statements of operations/income, statements of cash flows, statements of equity/deficit, comprehensive income, and genuine notes tables with line items and values.
- Do not return a table-of-contents entry, prose paragraph, audit report, signature, exhibit list, or a sentence that merely contains a dollar amount.
- Metric labels must be actual row labels, not full prose sentences.
- The chunk may begin or end inside a table. Return the visible table portion only when it still contains a title/header plus data rows.
- Do not output numerical row values in metadata.

Return JSON only, with no markdown or thinking text.
"""

TABLE_PROMPT = """Inspect this line-numbered chunk from a financial filing and identify the real financial tables visible in it.

Return only this JSON schema:
{{
  "tables": [
    {{
      "title": "short table title",
      "start_line": 123,
      "end_line": 145,
      "years": [2024, 2023],
      "metrics": ["Cash and cash equivalents", "Total assets"]
    }}
  ]
}}

Selection requirements:
- Use the global line numbers printed at the start of each line.
- A span must contain a real table header/column context and multiple value-bearing rows.
- Exclude table-of-contents lines even when they mention financial statements.
- Exclude narrative sentences and contractual prose with isolated numbers.
- Keep metrics concise and copied from actual row labels.

Line-numbered filing chunk:
{numbered_text}
"""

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
    # Keep the company identity but reduce common punctuation/suffix variation.
    key = re.sub(r"\bincorporated\b", "inc", key)
    key = re.sub(r"\bcorporation\b", "corp", key)
    key = re.sub(r"\blimited\b", "ltd", key)
    return " ".join(key.split())


def make_hash(text: str, length: int = 12) -> str:
    return hashlib.md5(text.encode("utf-8")).hexdigest()[:length]


def load_jsonl(path: str) -> List[Dict[str, Any]]:
    rows = []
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


def append_jsonl(path: str, record: Dict[str, Any]) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")




def fill_prompt(template: str, **kwargs: Any) -> str:
    """Safely fill prompt placeholders without treating JSON braces as format fields.

    Python str.format() treats every { ... } block as a placeholder, so prompt
    templates that contain JSON examples can raise KeyError, e.g. on
    "retrieval_items". This helper only replaces explicit placeholders like
    {question} and then converts escaped JSON braces {{ }} back to normal braces.
    """
    out = template
    for key, value in kwargs.items():
        out = out.replace("{" + key + "}", str(value))
    out = out.replace("{{", "{").replace("}}", "}")
    return out

def safe_json_loads(text: str) -> Dict[str, Any]:
    if text is None:
        raise ValueError("Empty LLM response")
    text = text.strip()
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?", "", text).strip()
        text = re.sub(r"```$", "", text).strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    start = text.find("{")
    end = text.rfind("}")
    if start == -1 or end == -1 or end <= start:
        raise ValueError(f"Could not parse JSON object from LLM response:\n{text[:1000]}")
    return json.loads(text[start:end + 1])


def call_llm_json(
    client: OpenAI,
    model: str,
    system_prompt: str,
    user_prompt: str,
    temperature: float,
    max_tokens: int,
    retries: int,
    sleep_seconds: float,
    disable_thinking: bool,
) -> Dict[str, Any]:
    last_error = None
    for attempt in range(retries):
        try:
            response = client.chat.completions.create(
                model=model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                temperature=temperature,
                max_tokens=max_tokens,
            )
            return safe_json_loads(response.choices[0].message.content or "")
        except Exception as exc:
            last_error = str(exc)
            time.sleep(sleep_seconds * (attempt + 1))
    raise RuntimeError(f"LLM JSON call failed: {last_error}")


def read_text_file(path: str) -> str:
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        return f.read()


SUPPORTED_FINANCIAL_EXTS = (".txt", ".md", ".html", ".htm")


def list_financial_doc_files(doc_dir: str) -> List[str]:
    """Return all candidate financial document files under doc_dir.

    Loong financial rows are inconsistent: sometimes row["doc"] contains a
    concrete file stem like "2020-f10k2019_boxscorebrands", while sometimes it
    contains only a company name like "1847 Holdings LLC". For company names,
    every file whose name contains that company name should be preprocessed.
    """
    paths: List[str] = []
    if not os.path.isdir(doc_dir):
        raise FileNotFoundError(f"Financial doc_dir does not exist: {doc_dir}")
    for root, _, files in os.walk(doc_dir):
        for filename in files:
            if filename.lower().endswith(SUPPORTED_FINANCIAL_EXTS):
                paths.append(os.path.join(root, filename))
    paths.sort()
    return paths


def build_doc_file_index(doc_dir: str) -> Dict[str, Any]:
    files = list_financial_doc_files(doc_dir)
    file_infos = []
    exact_by_base: Dict[str, List[str]] = {}
    exact_by_stem: Dict[str, List[str]] = {}
    for path in files:
        base = os.path.basename(path)
        stem = os.path.splitext(base)[0]
        base_key = normalize_company_key(base)
        stem_key = normalize_company_key(stem)
        info = {
            "path": path,
            "base": base,
            "stem": stem,
            "base_key": base_key,
            "stem_key": stem_key,
        }
        file_infos.append(info)
        exact_by_base.setdefault(base_key, []).append(path)
        exact_by_stem.setdefault(stem_key, []).append(path)
    return {
        "files": file_infos,
        "exact_by_base": exact_by_base,
        "exact_by_stem": exact_by_stem,
        "content_head_cache": {},
    }


def unique_paths(paths: List[str]) -> List[str]:
    out: List[str] = []
    seen = set()
    for path in paths:
        key = os.path.abspath(path)
        if key not in seen:
            seen.add(key)
            out.append(path)
    return out


def _alnum_length(text: Any) -> int:
    return len(re.sub(r"[^a-z0-9]", "", normalize_company_key(text)))


def _short_doc_token_match(query_key: str, filename_key: str) -> bool:
    """Match short document names only as complete normalized tokens.

    This prevents a benchmark document named ``C`` from matching every filename
    that merely contains the letter c.
    """
    q_tokens = normalize_company_key(query_key).split()
    f_tokens = normalize_company_key(filename_key).split()
    return bool(q_tokens) and all(token in f_tokens for token in q_tokens)


def resolve_doc_paths(doc_dir: str, doc_name: str, doc_file_index: Optional[Dict[str, Any]] = None) -> List[str]:
    """Resolve one query-scoped Loong document reference safely.

    Exact path/base/stem matches are always accepted. Long company names may
    use filename containment and a content-head fallback. Very short names
    (for example ``C``) are allowed only as complete filename tokens and never
    use reverse/content containment.
    """
    doc_name = normalize_space(doc_name)
    if not doc_name:
        return []

    raw = os.path.join(doc_dir, doc_name)
    candidates = [raw]
    _, ext = os.path.splitext(raw)
    if ext.lower() not in SUPPORTED_FINANCIAL_EXTS:
        for candidate_ext in SUPPORTED_FINANCIAL_EXTS:
            candidates.append(raw + candidate_ext)
    for path in candidates:
        if os.path.exists(path) and os.path.isfile(path):
            return [path]

    if doc_file_index is None:
        doc_file_index = build_doc_file_index(doc_dir)

    query_base = os.path.basename(doc_name)
    query_stem = os.path.splitext(query_base)[0]
    query_base_key = normalize_company_key(query_base)
    query_stem_key = normalize_company_key(query_stem)
    query_key = query_stem_key or query_base_key
    if not query_key:
        return []

    exact_matches: List[str] = []
    exact_matches.extend(doc_file_index.get("exact_by_stem", {}).get(query_stem_key, []))
    exact_matches.extend(doc_file_index.get("exact_by_base", {}).get(query_base_key, []))
    if exact_matches:
        return unique_paths(exact_matches)

    is_short = _alnum_length(query_key) < 4
    contains_matches: List[str] = []
    for info in doc_file_index.get("files", []):
        stem_key = info.get("stem_key", "")
        base_key = info.get("base_key", "")
        if is_short:
            matched = _short_doc_token_match(query_key, stem_key) or _short_doc_token_match(query_key, base_key)
        else:
            matched = query_key in stem_key or query_key in base_key
        if matched:
            contains_matches.append(info["path"])
    if contains_matches:
        return unique_paths(contains_matches)

    if is_short:
        return []

    reverse_contains: List[str] = []
    for info in doc_file_index.get("files", []):
        stem_key = info.get("stem_key", "")
        if stem_key and stem_key in query_key:
            reverse_contains.append(info["path"])
    if reverse_contains:
        return unique_paths(reverse_contains)

    content_matches: List[str] = []
    cache: Dict[str, str] = doc_file_index.setdefault("content_head_cache", {})
    for info in doc_file_index.get("files", []):
        path = info["path"]
        if path not in cache:
            try:
                cache[path] = normalize_company_key(read_text_file(path)[:60000])
            except Exception:
                cache[path] = ""
        if query_key and query_key in cache[path]:
            content_matches.append(path)
    return unique_paths(content_matches)

def select_financial_english_queries(
    loong_path: str,
    start_financial_query: int = 0,
    limit_financial_queries: Optional[int] = None,
) -> List[Dict[str, Any]]:
    rows = load_jsonl(loong_path)
    selected = []
    financial_seen = 0
    for source_row_index, row in enumerate(rows):
        if normalize_key(row.get("type", "")) != "financial":
            continue
        if normalize_key(row.get("language", "")) != "en":
            continue
        if financial_seen < start_financial_query:
            financial_seen += 1
            continue
        if limit_financial_queries is not None and len(selected) >= limit_financial_queries:
            break
        rec = dict(row)
        rec["source_row_index"] = source_row_index
        rec["financial_query_index"] = financial_seen
        rec["selected_query_index"] = len(selected)
        selected.append(rec)
        financial_seen += 1
    return selected


def find_heading_name_above_exact_registrant(text: str) -> str:
    lines = text.splitlines()
    for i, line in enumerate(lines):
        if "exact name of registrant" in line.lower():
            # Usually the registrant name is the nearest non-empty line above.
            for j in range(i - 1, max(-1, i - 8), -1):
                candidate = normalize_space(lines[j])
                if candidate and not re.search(r"registrant|commission|form 10-k|united states", candidate, re.I):
                    return candidate
    return ""


def collect_alias_context(text: str, max_chars: int = 18000) -> str:
    first_part = text[:6000]
    patterns = [
        r"name\s+was\s+changed",
        r"changed\s+(?:our|its|the)?\s*name",
        r"changed\s+from",
        r"formerly\s+known\s+as",
        r"previously\s+known\s+as",
        r"incorporated\s+.*?\s+as",
        r"predecessor",
        r"formerly",
    ]
    windows = [first_part]
    for pat in patterns:
        for m in re.finditer(pat, text, flags=re.IGNORECASE | re.DOTALL):
            start = max(0, m.start() - 1200)
            end = min(len(text), m.end() + 1800)
            windows.append(text[start:end])
    context = "\n\n---\n\n".join(windows)
    if len(context) > max_chars:
        context = context[:max_chars]
    return context


def clean_company_names(names: Any, fallback_name: str = "") -> List[str]:
    if isinstance(names, str):
        names = [names]
    if not isinstance(names, list):
        names = []
    output = []
    seen = set()
    for name in names:
        name = normalize_space(name)
        name = name.strip(" .,:;\"'()[]{}")
        if not name:
            continue
        # Remove labels sometimes returned by LLM.
        name = re.sub(r"^(current name|former name|registrant name)\s*:\s*", "", name, flags=re.I).strip()
        key = normalize_company_key(name)
        if not key or key in seen:
            continue
        seen.add(key)
        output.append(name)
    if fallback_name:
        key = normalize_company_key(fallback_name)
        if key and key not in seen:
            output.insert(0, fallback_name)
    return output


def extract_company_aliases(
    text: str,
    client: Optional[OpenAI],
    llm_model: str,
    temperature: float,
    max_tokens: int,
    retries: int,
    sleep_seconds: float,
    disable_thinking: bool,
    use_llm: bool = True,
) -> Tuple[List[str], Optional[str]]:
    fallback = find_heading_name_above_exact_registrant(text)
    if not use_llm or client is None:
        return clean_company_names([], fallback), None
    context = collect_alias_context(text)
    try:
        obj = call_llm_json(
            client=client,
            model=llm_model,
            system_prompt=ALIAS_SYSTEM_PROMPT,
            user_prompt=fill_prompt(ALIAS_PROMPT, context=context),
            temperature=temperature,
            max_tokens=max_tokens,
            retries=retries,
            sleep_seconds=sleep_seconds,
            disable_thinking=disable_thinking,
        )
        names = clean_company_names(obj.get("company_names", []), fallback)
        return names, None
    except Exception as exc:
        names = clean_company_names([], fallback)
        return names, str(exc)


def find_item8_section(text: str) -> Tuple[str, Dict[str, Any]]:
    """Return the body ITEM 8 section from a converted 10-K text.

    We need the actual financial-statement section, not the Table of Contents
    row. The function first tries robust regex headings, then a line-based
    fallback for filings where ITEM 8 and the title are split across lines.
    """
    # Regex path for clean headings.
    item8_patterns = [
        re.compile(r"(?im)^\s*ITEM\s+8\s*[\.:\-]?\s*FINANCIAL\s+STATEMENTS\s+AND\s+SUPPLEMENTARY\s+DATA\b.*$"),
        re.compile(r"(?im)^\s*ITEM\s+8\b.*FINANCIAL\s+STATEMENTS.*$"),
    ]
    item9_re = re.compile(r"(?im)^\s*ITEM\s+9\s*[\.:\-]?\s*(CHANGES|CONTROLS|OTHER|$).*$")

    candidates: List[Tuple[int, int, int, str, str]] = []
    for item8_re in item8_patterns:
        for m in item8_re.finditer(text):
            start = m.start()
            end = len(text)
            next9 = item9_re.search(text, pos=m.end())
            if next9:
                end = next9.start()
            span = end - start
            section = text[start:end].strip()
            # Skip obvious TOC rows unless nothing else exists.
            score = span
            if span < 2000:
                score -= 1000000
            if re.search(r"Report of Independent|Balance Sheets?|Statements? of|Cash Flows?|Notes to Financial", section, re.I):
                score += 5000
            candidates.append((score, start, end, m.group(0), "regex"))

    # Line-based fallback: ITEM 8 may be split from its title.
    lines = text.splitlines(keepends=True)
    offsets: List[int] = []
    pos = 0
    for line in lines:
        offsets.append(pos)
        pos += len(line)

    for i, line in enumerate(lines):
        line_norm = normalize_space(line)
        if not re.match(r"(?i)^ITEM\s+8\b", line_norm):
            continue
        window = " ".join(normalize_space(x) for x in lines[i:i + 4])
        if not re.search(r"(?i)FINANCIAL\s+STATEMENTS", window):
            continue
        start = offsets[i]
        end = len(text)
        for j in range(i + 1, len(lines)):
            if re.match(r"(?i)^ITEM\s+9\b", normalize_space(lines[j])):
                end = offsets[j]
                break
        span = end - start
        section = text[start:end].strip()
        score = span
        if span < 2000:
            score -= 1000000
        if re.search(r"Report of Independent|Balance Sheets?|Statements? of|Cash Flows?|Notes to Financial", section, re.I):
            score += 5000
        candidates.append((score, start, end, window, "line_fallback"))

    if not candidates:
        return "", {"error": "ITEM 8 heading not found"}

    candidates.sort(reverse=True)
    score, start, end, heading, method = candidates[0]
    section = text[start:end].strip()
    if len(section) < 100:
        return "", {"error": "ITEM 8 section too short", "heading": normalize_space(heading), "span_chars": len(section)}

    return section, {
        "start_char": start,
        "end_char": end,
        "heading": normalize_space(heading),
        "span_chars": end - start,
        "method": method,
        "candidate_count": len(candidates),
    }

def numbered_lines(lines: List[str], start_line: int, end_line: int) -> str:
    out = []
    for line_no in range(start_line, end_line + 1):
        if 1 <= line_no <= len(lines):
            out.append(f"{line_no}: {lines[line_no - 1]}")
    return "\n".join(out)


def clean_years(years: Any) -> List[int]:
    found = []
    if isinstance(years, (int, float)):
        years = [years]
    if isinstance(years, str):
        years = re.findall(r"(?:19|20)\d{2}", years)
    if not isinstance(years, list):
        years = []
    for y in years:
        try:
            val = int(str(y).strip())
        except Exception:
            continue
        if 1900 <= val <= 2100 and val not in found:
            found.append(val)
    return found


def infer_years_from_text(text: str, max_years: int = 6) -> List[int]:
    """Infer reporting-column years, not every year mentioned by schedule rows.

    Financial tables such as debt-maturity schedules often contain future bucket
    labels (2025, 2026, 2027, ...). Those are row categories, not reporting
    periods, and must not become separate record entities.
    """
    lines = [normalize_space(x) for x in text.splitlines()[:30] if normalize_space(x)]
    probe = "\n".join(lines)

    anchor_matches = re.findall(
        r"(?i)\b(?:as\s+of|at)\s+(?:[A-Za-z]+\s+\d{1,2},?\s+)?((?:19|20)\d{2})\b",
        probe,
    )
    anchors: List[int] = []
    for y in anchor_matches:
        val = int(y)
        if val not in anchors:
            anchors.append(val)

    column_years: List[int] = []
    for line in lines:
        if re.search(r"(?:19|20)\d{2}\s*[-–—]\s*(?:[A-Za-z]+\s+)?(?:19|20)\d{2}", line):
            continue
        years = [int(y) for y in re.findall(r"(?:19|20)\d{2}", line)]
        if not years:
            continue
        lower = line.lower()
        looks_like_header = (
            len(years) >= 2
            or re.search(r"\b(?:year|years|month|months|quarter|quarters)\s+ended\b", lower)
            or re.search(r"\b(?:march|june|september|december)\s+\d{1,2}", lower)
        )
        if looks_like_header:
            for y in years:
                if y not in column_years:
                    column_years.append(y)

    schedule_like = bool(re.search(
        r"(?i)\b(?:maturit(?:y|ies)|future\s+minimum|contractual\s+obligations|"
        r"lease\s+payments|thereafter|amortization\s+schedule)\b",
        probe,
    ))
    if schedule_like:
        if anchors:
            return anchors[:1]
        schedule_years = [int(y) for y in re.findall(r"(?:19|20)\d{2}", probe)]
        if schedule_years:
            return [min(schedule_years)]

    if column_years:
        if anchors:
            anchor = anchors[0]
            column_years = [y for y in column_years if y <= anchor]
        if column_years:
            return column_years[:max_years]

    if anchors:
        return anchors[:max_years]

    found: List[int] = []
    for y in re.findall(r"(?:19|20)\d{2}", probe):
        val = int(y)
        if val not in found:
            found.append(val)
    if not found:
        return []

    base = min(found)
    compact = [y for y in found if base - 1 <= y <= base + 1]
    return compact[:max_years] or found[:1]


def is_sentence_like_metric(label: str) -> bool:
    label = normalize_space(label)
    words = re.findall(r"[A-Za-z]+", label)
    if len(label) > 180 or len(words) > 28:
        return True
    if len(words) >= 12 and re.search(
        r"\b(?:the|this|company|we|entered|agreed|recognized|represents|pursuant|during|following|issued|recorded|was|were|is|are|has|have|will|may)\b",
        label,
        flags=re.I,
    ):
        return True
    return False


def is_valid_metric_label(label: str) -> bool:
    label = normalize_space(label)
    key = normalize_key(label)
    if not label or not key or len(label) < 2:
        return False
    if key in {"note", "notes", "page", "table", "amount", "total"}:
        return False
    return not is_sentence_like_metric(label)


def clean_metrics(metrics: Any) -> List[str]:
    if isinstance(metrics, str):
        metrics = [metrics]
    if not isinstance(metrics, list):
        metrics = []
    output = []
    seen = set()
    bad = {
        "assets", "liabilities", "stockholders equity", "shareholders equity",
        "current assets", "current liabilities", "operating expenses",
        "operating activities", "investing activities", "financing activities",
        "supplementary information", "items not involving cash",
    }
    for metric in metrics:
        metric = normalize_space(metric)
        metric = re.sub(r"\s+\(note[s]?\s*\d+\)$", "", metric, flags=re.I).strip()
        metric = metric.strip(" .,:;\"'")
        if not metric:
            continue
        key = normalize_key(metric)
        if not key or key in seen:
            continue
        # Keep totals even if a section header is similar, but skip pure broad headers.
        if key in bad:
            continue
        seen.add(key)
        output.append(metric)
    return output


def infer_title_from_text(table_text: str) -> str:
    lines = [normalize_space(x) for x in table_text.splitlines() if normalize_space(x)]
    for line in lines[:8]:
        if re.search(r"balance sheet|statement|operations|income|cash flow|stockholders|shareholders|financial position|deficiency|equity", line, re.I):
            return line
    return lines[0][:100] if lines else "Financial table"


def infer_metrics_from_table_text(table_text: str) -> List[str]:
    """Infer financial row labels from table text when the LLM omits metrics.

    This is a fallback only. It extracts the left-side label from lines that
    appear to contain reported values, while skipping table headers and pure
    section headers.
    """
    metrics: List[str] = []
    seen = set()
    skip_patterns = [
        r"^for the years ended", r"^for the year ended", r"^as of", r"^december 31",
        r"^expressed in", r"^the accompanying notes", r"^arvana inc", r"^notes to",
        r"^page$", r"^f[- ]?\d+",
    ]
    value_pat = re.compile(r"(?:\$|\b\(?-?\d{1,3}(?:,\d{3})+(?:\.\d+)?\)?\b|\b\(?-?\d+\.\d+\)?\b|—)")
    for raw_line in table_text.splitlines():
        line = normalize_space(raw_line)
        if not line:
            continue
        key = normalize_key(line)
        if any(re.search(p, key) for p in skip_patterns):
            continue
        if re.fullmatch(r"(?:19|20)\d{2}(?:\s+(?:19|20)\d{2})*", key):
            continue
        if not value_pat.search(line):
            continue
        m = value_pat.search(line)
        if not m:
            continue
        label = line[:m.start()].strip(" .,:;-$")
        label = re.sub(r"\s+\(note[s]?\s*\d+\)$", "", label, flags=re.I).strip()
        label = re.sub(r"\s+note\s*\d+$", "", label, flags=re.I).strip()
        label = normalize_space(label)
        if len(label) < 2 or not re.search(r"[A-Za-z]", label):
            continue
        label_key = normalize_key(label)
        # Skip broad section headers without values; if they got here with a value, keep totals/loss/etc.
        if label_key in {"assets", "liabilities", "current assets", "current liabilities", "operating activities", "investing activities", "financing activities"}:
            continue
        if label_key and label_key not in seen:
            seen.add(label_key)
            metrics.append(label)
    return metrics[:100]


# ---------------------------------------------------------------------------
# Row-level financial passage construction
# ---------------------------------------------------------------------------
# The general EnSI-RAG index format is kept as:
#   [entity name / aliases][entity type][property|relation|aspect] -> passage_id
# For Loong Financial, entity = company, entity_type = company, and the aspect is
# a year-qualified financial metric such as "2024, net income". The passage is
# not the whole table anymore. It is one financial metric row plus inherited
# table context, so the final LLM can read the original evidence without losing
# column/year/unit information.

FINANCIAL_VALUE_RE = re.compile(
    r"(?:\$|\b\(?-?\d{1,3}(?:,\d{3})+(?:\.\d+)?\)?\b|\b\(?-?\d+\.\d+\)?\b|—|--|\bN/?A\b)",
    flags=re.I,
)


def infer_unit_scale_from_table_text(table_text: str) -> Dict[str, str]:
    """Infer table-level unit/scale context without extracting answer values."""
    head = "\n".join(table_text.splitlines()[:18])
    head_norm = normalize_space(head)
    scale = ""
    if re.search(r"in\s+thousands|\$\s*000|\(000s\)|thousands of", head_norm, re.I):
        scale = "in thousands"
    elif re.search(r"in\s+millions|\$\s*millions|millions of", head_norm, re.I):
        scale = "in millions"

    unit = ""
    if re.search(r"\$|dollars|usd|u\.s\.\s*dollars", head_norm, re.I):
        unit = "USD"
    elif scale and re.search(r"except\s+(?:share|shares|share\s+data|per\s+share)", head_norm, re.I):
        unit = "USD"
    elif re.search(r"\bshares?\b", head_norm, re.I) and not scale:
        unit = "shares"

    note_bits = []
    for line in table_text.splitlines()[:20]:
        line_n = normalize_space(line)
        if re.search(r"in\s+thousands|in\s+millions|except|unaudited|expressed in|amounts in", line_n, re.I):
            note_bits.append(line_n)
    return {
        "unit": unit,
        "scale": scale,
        "unit_scale_note": "; ".join(note_bits[:4]),
    }


def infer_unit_scale_with_nearby_context(
    filing_lines: List[str],
    start_line: int,
    end_line: int,
    table_text: str,
) -> Dict[str, str]:
    """Infer units from the table and a small, local pre-table context window.

    SEC text conversions often place "(in thousands)" a few lines above the span
    selected as the table. We only borrow an explicit nearby unit phrase; we do
    not apply a document-wide default.
    """
    base = infer_unit_scale_from_table_text(table_text)
    if base.get("scale") and base.get("unit_scale_note"):
        return base

    prefix_start = max(0, start_line - 26)
    prefix_end = max(0, start_line - 1)
    nearby_lines = filing_lines[prefix_start:prefix_end]
    explicit_lines: List[str] = []
    for raw in nearby_lines[-24:]:
        line = normalize_space(raw)
        if re.search(
            r"in\s+thousands|in\s+millions|in\s+billions|"
            r"\$\s*000|\(000s\)|except\s+per\s+share|"
            r"amounts?\s+in|expressed\s+in",
            line,
            flags=re.I,
        ):
            explicit_lines.append(line)

    if explicit_lines:
        borrowed = infer_unit_scale_from_table_text("\n".join(explicit_lines + table_text.splitlines()[:8]))
        if not base.get("scale") and borrowed.get("scale"):
            base["scale"] = borrowed["scale"]
        if not base.get("unit") and borrowed.get("unit"):
            base["unit"] = borrowed["unit"]
        notes = [
            normalize_space(x)
            for x in [base.get("unit_scale_note", ""), *explicit_lines[-3:]]
            if normalize_space(x)
        ]
        deduped: List[str] = []
        seen = set()
        for note in notes:
            key = normalize_key(note)
            if key and key not in seen:
                seen.add(key)
                deduped.append(note)
        base["unit_scale_note"] = "; ".join(deduped[:4])

    # A dollar sign in the row body is sufficient to identify USD even when the
    # scale phrase is absent.
    if not base.get("unit") and "$" in table_text:
        base["unit"] = "USD"
    return base


def _financial_numeric_values(text: Any) -> List[str]:
    values: List[str] = []
    for token in re.findall(r"\(?-?\$?\s*\d[\d,]*(?:\.\d+)?%?\)?", str(text or "")):
        cleaned = token.replace("$", "").replace(",", "").replace(" ", "").strip()
        negative = cleaned.startswith("(") and cleaned.endswith(")")
        cleaned = cleaned.strip("()")
        if cleaned.endswith("%"):
            cleaned = cleaned[:-1]
        try:
            value = float(cleaned)
        except Exception:
            continue
        if negative:
            value = -value
        values.append(str(int(value)) if value.is_integer() else str(value))
    return values


def _unit_metric_key(metric: Any) -> str:
    text = normalize_space(metric)
    # Keep the leaf metric and ignore a leading "Total" so that a primary
    # statement row can share unit context with the same MD&A subtotal row.
    if "/" in text:
        text = text.split("/")[-1].strip()
    text = re.sub(r"(?i)^total\s+", "", text).strip()
    return normalize_key(text)


def propagate_unit_context_within_document(passages: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Propagate explicit unit metadata only across duplicate metric/value rows.

    This handles cases where an MD&A copy omits "(in thousands)" but the same
    metric and first period values also appear in the primary statement with a
    complete header.
    """
    groups: Dict[Tuple[str, Tuple[str, ...]], List[Dict[str, Any]]] = {}
    for passage in passages:
        metric_key = _unit_metric_key(
            passage.get("metric_search_label")
            or passage.get("metric")
            or passage.get("metric_row_label")
        )
        years = passage.get("year", [])
        width = len(years) if isinstance(years, list) and years else 2
        values = _financial_numeric_values(passage.get("original_metric_row_text", ""))
        signature = tuple(values[:max(1, min(width, 3))])
        if metric_key and signature:
            groups.setdefault((metric_key, signature), []).append(passage)

    for members in groups.values():
        sources = [
            p for p in members
            if normalize_space(p.get("scale", "")) or normalize_space(p.get("unit_scale_note", ""))
        ]
        if not sources:
            continue
        sources.sort(
            key=lambda p: (
                bool(normalize_space(p.get("scale", ""))),
                bool(normalize_space(p.get("unit_scale_note", ""))),
                len(normalize_space(p.get("original_table_header_context", ""))),
            ),
            reverse=True,
        )
        source = sources[0]
        for target in members:
            changed = False
            for field in ["unit", "scale", "unit_scale_note"]:
                if not normalize_space(target.get(field, "")) and normalize_space(source.get(field, "")):
                    target[field] = source[field]
                    changed = True
            if changed:
                unit_line = (
                    f"UNIT_CONTEXT: unit={target.get('unit', '')}; "
                    f"scale={target.get('scale', '')}; "
                    f"note={target.get('unit_scale_note', '')}"
                )
                text = str(target.get("text", ""))
                if re.search(r"(?m)^UNIT_CONTEXT:.*$", text):
                    text = re.sub(r"(?m)^UNIT_CONTEXT:.*$", unit_line, text, count=1)
                else:
                    text = unit_line + "\n" + text
                target["text"] = text
                target["unit_context_propagated_from"] = source.get("passage_id", "")
    return passages


def is_probable_table_header_line(line: str) -> bool:
    key = normalize_key(line)
    if not key:
        return False
    if re.search(r"(?:19|20)\d{2}", line):
        return True
    if re.search(r"year[s]? ended|month[s]? ended|december 31|june 30|september 30|march 31|as of|unaudited|expressed in|in thousands|in millions|except", line, re.I):
        return True
    return False


def extract_table_header_context(table_text: str, max_lines: int = 18) -> str:
    """Keep original header/unit/year lines that must be inherited by each row passage."""
    lines = table_text.splitlines()
    header_lines: List[str] = []
    seen_value_row = False
    for raw in lines[:max_lines]:
        line = normalize_space(raw)
        if not line:
            continue
        # Once the first data row appears, stop except for obvious header lines.
        has_value = bool(FINANCIAL_VALUE_RE.search(line))
        prefix = line[:FINANCIAL_VALUE_RE.search(line).start()].strip() if has_value and FINANCIAL_VALUE_RE.search(line) else line
        if has_value and re.search(r"[A-Za-z]", prefix) and not is_probable_table_header_line(line):
            seen_value_row = True
            break
        header_lines.append(line)
    if not header_lines:
        # Conservative fallback: first few non-empty lines.
        for raw in lines[:8]:
            line = normalize_space(raw)
            if line:
                header_lines.append(line)
    # Deduplicate while preserving order.
    out = []
    seen = set()
    for line in header_lines:
        k = normalize_key(line)
        if k and k not in seen:
            seen.add(k)
            out.append(line)
    return "\n".join(out[:max_lines])


def clean_row_metric_label(label: str) -> str:
    label = normalize_space(label)
    label = label.strip(" .,:;-$")
    label = re.sub(r"\s+\(note[s]?\s*\d+\)$", "", label, flags=re.I).strip()
    label = re.sub(r"\s+note\s*\d+$", "", label, flags=re.I).strip()
    label = re.sub(r"\s+\.{2,}\s*$", "", label).strip()
    label = re.sub(r"\s+\(?-?\d+(?:,\d{3})*(?:\.\d+)?\)?$", "", label).strip()
    label = re.sub(r"[\s(]+$", "", label).strip()
    return normalize_space(label)


def metric_matches_llm_hint(row_label: str, llm_metrics: List[str]) -> bool:
    """Use LLM labels as corroboration while allowing concise table rows."""
    if not llm_metrics:
        return True
    row_key = normalize_key(row_label)
    if not row_key:
        return False
    for metric in llm_metrics:
        mk = normalize_key(metric)
        if mk and (row_key == mk or row_key in mk or mk in row_key):
            return True
    return is_valid_metric_label(row_label) and len(row_label.split()) <= 12


def canonical_cash_flow_section_heading(line: str) -> str:
    """Return a canonical cash-flow section name for a heading-like line."""
    key = normalize_key(line)
    if "cash flows from operating activities" in key or key == "operating activities":
        return "Cash flows from operating activities"
    if "cash flows from investing activities" in key or key == "investing activities":
        return "Cash flows from investing activities"
    if "cash flows from financing activities" in key or key == "financing activities":
        return "Cash flows from financing activities"
    return ""


def normalize_row_hierarchy(label: str, current_hierarchy: List[str]) -> Tuple[List[str], bool]:
    """Correct stale table hierarchy for subtotal and cash-summary rows.

    SEC text tables often omit a colon on section headings.  The old V3 parser
    therefore let a prior hierarchy leak into later rows, e.g. labelling
    ``Cash at end of period`` as a financing-activity row or labelling
    ``Total liabilities`` as a current-liability sub-row.  This function keeps
    useful hierarchy for detail rows but resets/overrides it when the row label
    itself establishes its semantic role.
    """
    key = normalize_key(label).replace(" ", "")

    # Explicit cash-flow subtotals define their own section, even if the parser
    # previously remained inside an operating-assets subsection.
    explicit_sections = [
        ("operatingactivities", "Cash flows from operating activities"),
        ("investingactivities", "Cash flows from investing activities"),
        ("financingactivities", "Cash flows from financing activities"),
    ]
    if any(token in key for token in ["netcashprovidedby", "netcashusedin", "netcashprovidedbyusedin"]):
        for token, section in explicit_sections:
            if token in key:
                return [section], True

    # These rows are statement-level summaries, not children of the preceding
    # cash-flow or balance-sheet subsection.
    reset_exact = {
        "totalassets",
        "totalliabilities",
        "totalliabilitiesandstockholdersequity",
        "totalliabilitiesandshareholdersequity",
        "totalliabilitiesandpartnercapitalnetassetvalue",
        "cashatbeginningofperiod",
        "cashatendofperiod",
        "cashandcashequivalentsatbeginningofperiod",
        "cashandcashequivalentsatendofperiod",
        "cashcash equivalentsandrestrictedcashatbeginningofperiod",
        "cashcash equivalentsandrestrictedcashatendofperiod",
        "netchangeincash",
        "netincreaseincash",
        "netdecreaseincash",
        "netincreasedecreaseincash",
        "netincreasedecreaseincashcashequivalentsandrestrictedcash",
    }
    if key in reset_exact:
        return [], False
    if key.startswith("cashatbeginningofperiod") or key.startswith("cashatendofperiod"):
        return [], False
    if "atbeginningofperiod" in key and "cash" in key:
        return [], False
    if "atendofperiod" in key and "cash" in key:
        return [], False
    if key == "totalliabilities" or key.startswith("totalliabilitiesand"):
        return [], False
    if key == "totalassets":
        return [], False

    return list(current_hierarchy), False


def extract_metric_rows_from_table_text(
    table_text: str,
    llm_metrics: Optional[List[str]] = None,
    table_start_line: Optional[int] = None,
) -> List[Dict[str, Any]]:
    """Extract one row object per financial metric line from an original table span.

    The function preserves original row text. It does not extract answer values
    into the index. Values remain inside row passage text for the final LLM.
    """
    llm_metrics = clean_metrics(llm_metrics or [])
    rows: List[Dict[str, Any]] = []
    seen = set()
    current_hierarchy: List[str] = []
    raw_lines = table_text.splitlines()
    skip_prefixes = [
        "for the years ended", "for the year ended", "for the months ended",
        "for the three months ended", "for the six months ended", "for the nine months ended",
        "as of", "december 31", "june 30", "september 30", "march 31",
        "expressed in", "in thousands", "in millions", "the accompanying notes",
        "see accompanying", "page", "f ", "notes to",
    ]
    for local_idx, raw_line in enumerate(raw_lines, start=1):
        line = normalize_space(raw_line)
        if not line:
            continue
        key = normalize_key(line)
        if not key:
            continue
        if any(key.startswith(p) for p in skip_prefixes):
            continue
        if re.fullmatch(r"(?:19|20)\d{2}(?:\s+(?:19|20)\d{2})*", key):
            continue

        value_match = FINANCIAL_VALUE_RE.search(line)
        if not value_match:
            # Cash-flow section headings frequently omit a trailing colon.
            canonical_section = canonical_cash_flow_section_heading(line.rstrip(":"))
            if canonical_section:
                current_hierarchy = [canonical_section]
            # Track other broad table-internal group headings, e.g. "Operating expenses:".
            elif re.search(r"[A-Za-z]", line) and len(line) <= 80 and line.rstrip().endswith(":"):
                heading = clean_row_metric_label(line.rstrip(":"))
                if heading:
                    current_hierarchy = [heading]
            continue

        label = clean_row_metric_label(line[:value_match.start()])
        if not label or len(label) < 2 or not re.search(r"[A-Za-z]", label):
            continue
        if not is_valid_metric_label(label):
            continue
        value_region = line[value_match.start():]
        value_count = len(FINANCIAL_VALUE_RE.findall(value_region))
        if value_count <= 1 and (len(label) > 100 or len(label.split()) > 16):
            continue
        label_key = normalize_key(label)
        if label_key in {
            "assets", "liabilities", "stockholders equity", "shareholders equity",
            "current assets", "current liabilities", "operating activities",
            "investing activities", "financing activities",
        }:
            continue
        if not metric_matches_llm_hint(label, llm_metrics):
            continue

        hierarchy, clear_hierarchy_after = normalize_row_hierarchy(label, current_hierarchy)
        full_metric = label
        if hierarchy and normalize_key(hierarchy[-1]) not in normalize_key(label):
            # Keep hierarchy in metadata/search text without changing the display row label.
            full_metric = f"{hierarchy[-1]} / {label}"
        dedupe_key = normalize_key(full_metric)
        if dedupe_key in seen:
            continue
        seen.add(dedupe_key)
        abs_line = (table_start_line or 1) + local_idx - 1
        rows.append({
            "metric": label,
            "metric_with_hierarchy": full_metric,
            "metric_hierarchy": hierarchy,
            "raw_row_text": raw_line.rstrip(),
            "row_text_normalized": line,
            "row_start_line": abs_line,
            "row_end_line": abs_line,
            "local_row_number": local_idx,
        })
        if clear_hierarchy_after:
            current_hierarchy = []
    return rows[:300]


def build_row_passage_text(
    company_aliases: List[str],
    title: str,
    years: List[int],
    metric_row: Dict[str, Any],
    header_context: str,
    unit_context: Dict[str, str],
    source_file: str,
    table_start_line: int,
    table_end_line: int,
) -> str:
    alias_text = "; ".join(company_aliases)
    year_text = ", ".join(str(y) for y in years) if years else "unknown"
    lines = [
        f"ENTITY: {alias_text}",
        "ENTITY_TYPE: company",
        f"TABLE_TITLE: {title}",
        f"YEARS_SHOWN_IN_TABLE: {year_text}",
    ]
    if unit_context.get("unit") or unit_context.get("scale") or unit_context.get("unit_scale_note"):
        lines.append(f"UNIT_CONTEXT: unit={unit_context.get('unit', '')}; scale={unit_context.get('scale', '')}; note={unit_context.get('unit_scale_note', '')}")
    if header_context:
        lines.extend(["ORIGINAL_TABLE_HEADER_CONTEXT:", header_context])
    hierarchy = metric_row.get("metric_hierarchy") or []
    if hierarchy:
        lines.append(f"METRIC_HIERARCHY: {' / '.join(hierarchy)}")
    lines.extend([
        f"METRIC_ROW_LABEL: {metric_row.get('metric', '')}",
        f"METRIC_SEARCH_LABEL: {metric_row.get('metric_with_hierarchy', metric_row.get('metric', ''))}",
        f"SOURCE_FILE: {source_file}",
        f"SOURCE_TABLE_LINES: {table_start_line}-{table_end_line}",
        f"SOURCE_ROW_LINE: {metric_row.get('row_start_line')}",
        "ORIGINAL_METRIC_ROW_TEXT:",
        str(metric_row.get("raw_row_text", "")),
    ])
    return "\n".join(lines).strip()


def looks_like_financial_table(text: str) -> bool:
    has_year = bool(re.search(r"(?:19|20)\d{2}", text))
    moneyish = len(re.findall(r"\$|\([0-9,]+\)|\b[0-9]{1,3}(?:,[0-9]{3})+\b", text)) >= 2
    lines = [ln for ln in text.splitlines() if normalize_space(ln)]
    return has_year and moneyish and len(lines) >= 4


def merge_table_specs(specs: List[Dict[str, Any]], total_lines: int) -> List[Dict[str, Any]]:
    cleaned = []
    for spec in specs:
        try:
            start = int(spec.get("start_line"))
            end = int(spec.get("end_line"))
        except Exception:
            continue
        if start < 1 or end < start or start > total_lines:
            continue
        end = min(end, total_lines)
        title = normalize_space(spec.get("title", "")) or "Financial table"
        years = clean_years(spec.get("years", []))
        metrics = clean_metrics(spec.get("metrics", []))
        cleaned.append({
            "title": title,
            "start_line": start,
            "end_line": end,
            "years": years,
            "metrics": metrics,
        })

    cleaned.sort(key=lambda x: (x["start_line"], -(x["end_line"] - x["start_line"])))
    merged: List[Dict[str, Any]] = []
    for spec in cleaned:
        duplicate_idx = None
        for i, old in enumerate(merged):
            overlap = max(0, min(spec["end_line"], old["end_line"]) - max(spec["start_line"], old["start_line"]) + 1)
            spec_len = spec["end_line"] - spec["start_line"] + 1
            old_len = old["end_line"] - old["start_line"] + 1
            if overlap / max(1, min(spec_len, old_len)) >= 0.60:
                duplicate_idx = i
                break
        if duplicate_idx is None:
            merged.append(spec)
        else:
            old = merged[duplicate_idx]
            # Keep the wider span, merge metadata.
            if (spec["end_line"] - spec["start_line"]) > (old["end_line"] - old["start_line"]):
                base, other = dict(spec), old
            else:
                base, other = dict(old), spec
            years = []
            for y in base.get("years", []) + other.get("years", []):
                if y not in years:
                    years.append(y)
            metrics = []
            seen = set()
            for m in base.get("metrics", []) + other.get("metrics", []):
                k = normalize_key(m)
                if k and k not in seen:
                    seen.add(k)
                    metrics.append(m)
            base["years"] = years
            base["metrics"] = metrics
            merged[duplicate_idx] = base
    return merged


def _probable_value_row_count(text: str) -> int:
    count = 0
    for raw in text.splitlines():
        line = normalize_space(raw)
        if not line:
            continue
        m = FINANCIAL_VALUE_RE.search(line)
        if not m:
            continue
        label = clean_row_metric_label(line[:m.start()])
        if label and is_valid_metric_label(label):
            count += 1
    return count


def fallback_table_specs(item8_text: str) -> List[Dict[str, Any]]:
    """Conservative fallback that rejects TOCs and narrative amount sentences."""
    lines = item8_text.splitlines()
    title_re = re.compile(
        r"(?:condensed\s+)?(?:consolidated\s+)?(?:balance sheets?|statements? of (?:operations|income|loss|cash flows?|financial position|changes? in .*?(?:equity|deficit|corpus)|stockholders.? equity|shareholders.? equity)|comprehensive income|distributable income)",
        re.I,
    )
    specs: List[Dict[str, Any]] = []
    for i, raw in enumerate(lines):
        title_line = normalize_space(raw)
        if not title_re.search(title_line):
            continue
        probe = "\n".join(lines[i:min(len(lines), i + 24)])
        if not infer_years_from_text(probe):
            continue
        end = min(len(lines), i + 150)
        for j in range(i + 8, min(len(lines), i + 150)):
            nxt = normalize_space(lines[j])
            partial = "\n".join(lines[i:j])
            if title_re.search(nxt) and _probable_value_row_count(partial) >= 3:
                end = j - 1
                break
            if re.search(r"^notes to .*financial statements", nxt, re.I) and _probable_value_row_count(partial) >= 3:
                end = j - 1
                break
            if re.search(r"the accompanying notes are an integral part", nxt, re.I):
                end = j
                break
        start = max(1, i - 1)
        text = "\n".join(lines[start - 1:end])
        if _probable_value_row_count(text) < 3 or not looks_like_financial_table(text):
            continue
        specs.append({
            "title": title_line or infer_title_from_text(text),
            "start_line": start,
            "end_line": end,
            "years": infer_years_from_text(text),
            "metrics": [],
        })
    return specs


def extract_table_specs_with_llm(
    item8_text: str,
    client: Optional[OpenAI],
    llm_model: str,
    temperature: float,
    max_tokens: int,
    retries: int,
    sleep_seconds: float,
    disable_thinking: bool,
    chunk_lines: int,
    overlap_lines: int,
    use_llm: bool = True,
) -> Tuple[List[Dict[str, Any]], List[str], Dict[str, Any]]:
    """Use the LLM to locate table spans inside ITEM 8.

    This function intentionally trusts the LLM table spans. It does not discard
    a returned table just because a simple regex thinks it does not look like a
    table; regex validation is too brittle for converted SEC filings. If the LLM
    fails to return any table, we optionally run a conservative heuristic fallback
    and mark that in diagnostics.
    """
    lines = item8_text.splitlines()
    errors: List[str] = []
    specs: List[Dict[str, Any]] = []
    diagnostics: Dict[str, Any] = {
        "item8_num_lines": len(lines),
        "llm_enabled": bool(use_llm and client is not None),
        "llm_calls": 0,
        "raw_llm_table_specs": 0,
        "merged_llm_table_specs": 0,
        "used_heuristic_fallback": False,
    }

    if use_llm and client is not None:
        start = 1
        while start <= len(lines):
            end = min(len(lines), start + chunk_lines - 1)
            chunk = numbered_lines(lines, start, end)
            if len(normalize_space(chunk)) < 100:
                break
            diagnostics["llm_calls"] += 1
            try:
                obj = call_llm_json(
                    client=client,
                    model=llm_model,
                    system_prompt=TABLE_SYSTEM_PROMPT,
                    user_prompt=fill_prompt(TABLE_PROMPT, numbered_text=chunk),
                    temperature=temperature,
                    max_tokens=max_tokens,
                    retries=retries,
                    sleep_seconds=sleep_seconds,
                    disable_thinking=disable_thinking,
                )
                tables = obj.get("tables", [])
                if isinstance(tables, list):
                    valid = [x for x in tables if isinstance(x, dict)]
                    specs.extend(valid)
                    diagnostics["raw_llm_table_specs"] += len(valid)
            except Exception as exc:
                errors.append(f"LLM table extraction chunk {start}-{end}: {exc}")
            if end >= len(lines):
                break
            start = max(start + 1, end - overlap_lines + 1)

    merged = merge_table_specs(specs, len(lines))
    diagnostics["merged_llm_table_specs"] = len(merged)

    # Fallback only if the LLM did not locate any table. The metadata will show
    # used_heuristic_fallback=True, so you can filter these cases during analysis.
    if not merged:
        fallback = fallback_table_specs(item8_text)
        merged = merge_table_specs(fallback, len(lines))
        if merged:
            diagnostics["used_heuristic_fallback"] = True
        elif errors:
            errors.append("LLM extraction failed and heuristic fallback found no tables")

    diagnostics["final_table_specs"] = len(merged)
    return merged, errors, diagnostics



def extract_table_specs_from_full_form10k(
    filing_text: str,
    client: Optional[OpenAI],
    llm_model: str,
    temperature: float,
    max_tokens: int,
    retries: int,
    sleep_seconds: float,
    disable_thinking: bool,
    use_llm: bool = True,
    chunk_lines: int = 260,
    overlap_lines: int = 35,
) -> Tuple[List[Dict[str, Any]], List[str], Dict[str, Any]]:
    """Locate tables across a full filing with bounded overlapping chunks."""
    specs, errors, diagnostics = extract_table_specs_with_llm(
        item8_text=filing_text,
        client=client,
        llm_model=llm_model,
        temperature=temperature,
        max_tokens=max_tokens,
        retries=retries,
        sleep_seconds=sleep_seconds,
        disable_thinking=disable_thinking,
        chunk_lines=chunk_lines,
        overlap_lines=overlap_lines,
        use_llm=use_llm,
    )
    diagnostics.update({
        "mode": "chunked_full_filing_table_selection",
        "full_doc_num_lines": len(filing_text.splitlines()),
        "full_doc_num_chars": len(filing_text),
        "chunk_lines": chunk_lines,
        "overlap_lines": overlap_lines,
    })
    return specs, errors, diagnostics


def build_query_maps(selected_queries: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    query_maps = []
    for q in selected_queries:
        docs = q.get("doc", [])
        if isinstance(docs, str):
            docs = [docs]
        selected_idx = int(q["selected_query_index"])
        source_idx = int(q["source_row_index"])
        qid = q.get("id", f"loong_financial_{selected_idx:05d}")
        query_maps.append({
            "query_index": selected_idx,
            "selected_query_index": selected_idx,
            "global_query_index": source_idx,
            "financial_query_index": int(q["financial_query_index"]),
            "source_row_index": source_idx,
            "question_id": qid,
            "query_id": qid,
            "question": normalize_space(q.get("question", "")),
            "instruction": normalize_space(q.get("instruction", "")),
            "answer": normalize_space(q.get("answer", "")),
            "docs": docs,
            "level": q.get("level"),
            "set": q.get("set"),
            "length": q.get("length"),
            "type": q.get("type"),
            "language": q.get("language"),
        })
    return query_maps


def build_loong_financial_passages(
    loong_path: str,
    doc_dir: str,
    output_dir: str,
    start_financial_query: int = 0,
    limit_financial_queries: Optional[int] = None,
    base_url: str = DEFAULT_BASE_URL,
    api_key: str = DEFAULT_API_KEY,
    llm_model: str = DEFAULT_LLM_MODEL,
    temperature: float = 0.0,
    max_tokens_alias: int = 1024,
    max_tokens_tables: int = 4096,
    retries: int = 3,
    sleep_seconds: float = 2.0,
    disable_thinking: bool = False,
    chunk_lines: int = 260,
    overlap_lines: int = 35,
    use_llm: bool = True,
    resume: bool = True,
) -> None:
    os.makedirs(output_dir, exist_ok=True)
    passages_path = os.path.join(output_dir, "passages.jsonl")
    query_map_path = os.path.join(output_dir, "query_passage_map.jsonl")
    doc_meta_path = os.path.join(output_dir, "doc_metadata.jsonl")
    metadata_path = os.path.join(output_dir, "metadata.json")

    selected = select_financial_english_queries(
        loong_path=loong_path,
        start_financial_query=start_financial_query,
        limit_financial_queries=limit_financial_queries,
    )
    if not selected:
        raise ValueError("No English financial queries selected from loong.jsonl")

    query_maps = build_query_maps(selected)
    write_jsonl(query_map_path, query_maps)

    docs_to_query_indices: Dict[str, List[int]] = {}
    docs_to_source_rows: Dict[str, List[int]] = {}
    for qmap in query_maps:
        for doc_name in qmap.get("docs", []):
            docs_to_query_indices.setdefault(doc_name, []).append(int(qmap["query_index"]))
            docs_to_source_rows.setdefault(doc_name, []).append(int(qmap["source_row_index"]))

    if use_llm and OpenAI is None:
        raise ImportError("The openai package is required when LLM extraction is enabled. Install openai or pass --no_llm for heuristic debugging.")
    client = OpenAI(base_url=base_url, api_key=api_key) if use_llm else None

    existing_doc_ids = set()
    existing_passages: List[Dict[str, Any]] = []
    if resume and os.path.exists(doc_meta_path) and os.path.exists(passages_path):
        clean_meta: List[Dict[str, Any]] = []
        for rec in load_jsonl(doc_meta_path):
            doc_id = normalize_space(rec.get("doc_id", ""))
            diagnostics = rec.get("table_diagnostics") or {}
            errors = rec.get("table_errors") or []
            try:
                num_tables = int(rec.get("num_tables", 0) or 0)
            except Exception:
                num_tables = 0
            if doc_id and num_tables > 0 and not errors and not diagnostics.get("used_heuristic_fallback", False):
                existing_doc_ids.add(doc_id)
                clean_meta.append(rec)
        existing_passages = [
            rec for rec in load_jsonl(passages_path)
            if normalize_space(rec.get("doc_id", "")) in existing_doc_ids
        ]
        write_jsonl(passages_path, existing_passages)
        write_jsonl(doc_meta_path, clean_meta)
    else:
        # Fresh run: clear old files.
        for p in (passages_path, doc_meta_path):
            if os.path.exists(p):
                os.remove(p)

    all_passages = list(existing_passages)
    doc_metadata = []

    # Resolve Loong doc references to actual files. A single doc reference may
    # resolve to multiple filings when the reference is a company name. Multiple
    # doc references may also resolve to the same file, so aggregate query ids by
    # actual file path before preprocessing.
    doc_file_index = build_doc_file_index(doc_dir)
    resolved_files: Dict[str, Dict[str, Any]] = {}
    missing_docs: List[Dict[str, Any]] = []

    for doc_name in sorted(docs_to_query_indices):
        paths = resolve_doc_paths(doc_dir, doc_name, doc_file_index=doc_file_index)
        if not paths:
            missing_docs.append({
                "doc_name": doc_name,
                "source_query_indices": sorted(set(docs_to_query_indices.get(doc_name, []))),
                "source_row_indices": sorted(set(docs_to_source_rows.get(doc_name, []))),
                "reason": "No file matched by exact filename/stem, filename containment, or content-head containment.",
            })
            continue

        for path in paths:
            key = os.path.abspath(path)
            rec = resolved_files.setdefault(key, {
                "path": path,
                "source_doc_names": [],
                "source_query_indices": [],
                "source_row_indices": [],
            })
            if doc_name not in rec["source_doc_names"]:
                rec["source_doc_names"].append(doc_name)
            rec["source_query_indices"].extend(docs_to_query_indices.get(doc_name, []))
            rec["source_row_indices"].extend(docs_to_source_rows.get(doc_name, []))

    for file_info in tqdm(list(resolved_files.values()), desc="Building Loong financial table passages"):
        doc_path = file_info["path"]
        doc_id = os.path.splitext(os.path.basename(doc_path))[0]
        source_doc_names = sorted(set(file_info.get("source_doc_names", [])))
        source_query_indices = sorted(set(int(x) for x in file_info.get("source_query_indices", [])))
        source_row_indices = sorted(set(int(x) for x in file_info.get("source_row_indices", [])))

        if resume and doc_id in existing_doc_ids:
            continue

        raw_text = read_text_file(doc_path)
        aliases, alias_error = extract_company_aliases(
            text=raw_text,
            client=client,
            llm_model=llm_model,
            temperature=temperature,
            max_tokens=max_tokens_alias,
            retries=retries,
            sleep_seconds=sleep_seconds,
            disable_thinking=disable_thinking,
            use_llm=use_llm,
        )
        # The benchmark/source name is the preferred current display name. Keep
        # former registrant names as aliases, but never let a longer former name
        # silently become the canonical company.
        aliases = clean_company_names(list(source_doc_names) + list(aliases))
        # New Loong Financial passage definition:
        # Give the LLM the entire Form 10-K and let it select the financial
        # statement tables. Each returned global line span becomes one passage.
        item8_meta = {
            "mode": "not_used",
            "note": "Full Form 10-K is passed to the LLM; table_start_line/table_end_line are global filing line numbers.",
        }
        table_specs, table_errors, table_diagnostics = extract_table_specs_from_full_form10k(
            filing_text=raw_text,
            client=client,
            llm_model=llm_model,
            temperature=temperature,
            max_tokens=max_tokens_tables,
            retries=retries,
            sleep_seconds=sleep_seconds,
            disable_thinking=disable_thinking,
            use_llm=use_llm,
            chunk_lines=chunk_lines,
            overlap_lines=overlap_lines,
        )

        filing_lines = raw_text.splitlines()
        doc_passages = []
        doc_table_count = 0
        doc_row_count = 0
        for spec in table_specs:
            start_line = int(spec["start_line"])
            end_line = int(spec["end_line"])
            table_text = "\n".join(filing_lines[start_line - 1:end_line]).strip()
            # Trust the LLM's table span. Do not discard it with brittle regex
            # validation; converted 10-K tables often look unusual in plain text.
            table_validation_warning = None
            if not looks_like_financial_table(table_text):
                table_validation_warning = "LLM returned a span that did not pass the weak financial-table regex check; kept because LLM is the table identifier."
            llm_metrics = clean_metrics(spec.get("metrics", []))
            title = normalize_space(spec.get("title", "")) or infer_title_from_text(table_text)
            header_context = extract_table_header_context(table_text)
            header_years = infer_years_from_text(f"{title}\n{header_context}")
            llm_years = clean_years(spec.get("years", []))
            if header_years:
                years = header_years
            else:
                years = infer_years_from_text(f"{title}\n{table_text[:3000]}") or llm_years[:2]
            unit_context = infer_unit_scale_with_nearby_context(
                filing_lines=filing_lines,
                start_line=start_line,
                end_line=end_line,
                table_text=table_text,
            )
            table_hash = make_hash(f"{doc_id}\n{start_line}\n{end_line}\n{table_text}", 12)
            table_id = f"loong_fintable_{doc_table_count:05d}_{table_hash}"
            doc_table_count += 1
            metric_rows = extract_metric_rows_from_table_text(
                table_text=table_text,
                llm_metrics=llm_metrics,
                table_start_line=start_line,
            )
            # If row parsing fails but the LLM gave metric names, keep an inspectable
            # fallback passage per metric. This fallback is marked explicitly and
            # includes the original table text because a precise row could not be
            # aligned. Normal successful output remains one original row per passage.
            if not metric_rows and llm_metrics:
                metric_rows = [
                    {
                        "metric": m,
                        "metric_with_hierarchy": m,
                        "metric_hierarchy": [],
                        "raw_row_text": "ROW_NOT_ALIGNED_FROM_ORIGINAL_TABLE; see SOURCE_TABLE_TEXT_FALLBACK below.",
                        "row_text_normalized": "",
                        "row_start_line": None,
                        "row_end_line": None,
                        "local_row_number": None,
                        "row_alignment_warning": "Could not align this LLM metric to a specific original table row.",
                    }
                    for m in llm_metrics
                ]

            llm_error_base = None
            if table_errors:
                llm_error_base = "; ".join(table_errors[:3])
            if table_validation_warning:
                llm_error_base = (llm_error_base + "; " if llm_error_base else "") + table_validation_warning

            for metric_row in metric_rows:
                row_text = build_row_passage_text(
                    company_aliases=aliases,
                    title=title,
                    years=years,
                    metric_row=metric_row,
                    header_context=header_context,
                    unit_context=unit_context,
                    source_file=os.path.basename(doc_path),
                    table_start_line=start_line,
                    table_end_line=end_line,
                )
                if metric_row.get("row_alignment_warning"):
                    row_text = row_text + "\nSOURCE_TABLE_TEXT_FALLBACK:\n" + table_text
                row_hash = make_hash(
                    f"{doc_id}\n{start_line}\n{end_line}\n{metric_row.get('metric_with_hierarchy')}\n{metric_row.get('raw_row_text')}",
                    12,
                )
                passage_id = f"loong_finrow_{len(all_passages) + len(doc_passages):08d}_{row_hash}"
                metric = normalize_space(metric_row.get("metric_with_hierarchy") or metric_row.get("metric") or "")
                association_names = [f"{y}, {metric}" for y in years]
                llm_error = llm_error_base
                if metric_row.get("row_alignment_warning"):
                    llm_error = (llm_error + "; " if llm_error else "") + metric_row["row_alignment_warning"]
                record = {
                    "passage_id": passage_id,
                    "passage_type": "financial_metric_row",
                    "doc_id": doc_id,
                    "source_doc_name": source_doc_names[0] if source_doc_names else doc_id,
                    "source_doc_names": source_doc_names,
                    "source_file": os.path.basename(doc_path),
                    "entity_type": "company",
                    "title": title,
                    "text": row_text,
                    "company": aliases,
                    "year": years,
                    "reporting_years": years,
                    "metric": metric,
                    "metrics": [metric],
                    "association_kind": "aspect",
                    "association_names": association_names,
                    "table_id": table_id,
                    "source_table_passage_id": table_id,
                    "table_start_line": start_line,
                    "table_end_line": end_line,
                    "row_start_line": metric_row.get("row_start_line"),
                    "row_end_line": metric_row.get("row_end_line"),
                    "metric_hierarchy": metric_row.get("metric_hierarchy", []),
                    "metric_row_label": metric_row.get("metric", metric),
                    "metric_search_label": metric,
                    "original_table_header_context": header_context,
                    "original_metric_row_text": metric_row.get("raw_row_text", ""),
                    "unit": unit_context.get("unit", ""),
                    "scale": unit_context.get("scale", ""),
                    "unit_scale_note": unit_context.get("unit_scale_note", ""),
                    "item8_start_char": item8_meta.get("start_char"),
                    "item8_end_char": item8_meta.get("end_char"),
                    "source_query_indices": source_query_indices,
                    "source_row_indices": source_row_indices,
                    "llm_error": llm_error,
                }
                doc_passages.append(record)
                doc_row_count += 1
        doc_passages = propagate_unit_context_within_document(doc_passages)
        for p in doc_passages:
            append_jsonl(passages_path, p)
        all_passages.extend(doc_passages)

        meta = {
            "doc_id": doc_id,
            "source_doc_name": source_doc_names[0] if source_doc_names else doc_id,
            "source_doc_names": source_doc_names,
            "source_file": os.path.basename(doc_path),
            "company": aliases,
            "alias_error": alias_error,
            "item8_meta": item8_meta,
            "num_tables": doc_table_count,
            "num_row_passages": len(doc_passages),
            "num_table_specs_from_llm_or_fallback": len(table_specs),
            "table_diagnostics": table_diagnostics,
            "table_errors": table_errors,
            "quality_status": "fallback" if table_diagnostics.get("used_heuristic_fallback") else ("error" if table_errors else "ok"),
            "source_query_indices": source_query_indices,
            "source_row_indices": source_row_indices,
        }
        append_jsonl(doc_meta_path, meta)
        doc_metadata.append(meta)

    if missing_docs:
        missing_docs_path = os.path.join(output_dir, "missing_docs.jsonl")
        write_jsonl(missing_docs_path, missing_docs)
        print(f"Warning: {len(missing_docs)} Loong doc references could not be resolved. See {missing_docs_path}")

    # Query-isolated policy: never union aliases across physical filings.
    # Each passage keeps only its source-document names plus aliases extracted
    # from that same filing. This prevents one query's companies from being
    # merged with one another.
    passages = load_jsonl(passages_path) if os.path.exists(passages_path) else []
    cleaned_passages: List[Dict[str, Any]] = []
    for rec in passages:
        source_names = rec.get("source_doc_names", [])
        if isinstance(source_names, str):
            source_names = [source_names]
        source_names = clean_company_names(source_names)
        aliases = rec.get("company", [])
        if isinstance(aliases, str):
            aliases = [aliases]
        allowed_short = {normalize_company_key(x) for x in source_names if _alnum_length(x) < 4}
        local_aliases: List[str] = []
        seen_aliases = set()
        for name in list(source_names) + list(aliases):
            name = normalize_space(name).strip(" .,:;\"'()[]{}")
            key = normalize_company_key(name)
            if not key or key in seen_aliases:
                continue
            if _alnum_length(name) < 4 and key not in allowed_short:
                continue
            seen_aliases.add(key)
            local_aliases.append(name)
        new_rec = dict(rec)
        new_rec["company"] = local_aliases or source_names
        cleaned_passages.append(new_rec)
    alias_components: Dict[str, List[str]] = {}
    write_jsonl(passages_path, cleaned_passages)

    with open(metadata_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "dataset": "Loong financial English",
                "loong_path": loong_path,
                "doc_dir": doc_dir,
                "start_financial_query": start_financial_query,
                "limit_financial_queries": limit_financial_queries,
                "num_selected_queries": len(query_maps),
                "num_loong_doc_refs": len(docs_to_query_indices),
                "num_resolved_files": len(resolved_files),
                "num_missing_doc_refs": len(missing_docs),
                "missing_docs": missing_docs,
                "num_passages": len(cleaned_passages),
                "passage_definition": "The LLM first selects financial-statement tables from the full Form 10-K; each final passage is one metric row plus inherited table header/year/unit context.",
                "index_design": "[entity name / aliases][entity type=company][year + metric aspect] -> row passage_id; values are not stored as index answers.",
                "alias_components": alias_components,
                "query_isolated": True,
                "alias_policy": "filing-local only; no cross-document union",
            },
            f,
            indent=2,
            ensure_ascii=False,
        )

    print(f"Wrote query map: {query_map_path}")
    print(f"Wrote passages: {passages_path}")
    print(f"Wrote doc metadata: {doc_meta_path}")
    print(f"Selected queries: {len(query_maps)}")
    print(f"Loong doc references: {len(docs_to_query_indices)}")
    print(f"Resolved actual files: {len(resolved_files)}")
    print(f"Missing doc references: {len(missing_docs)}")
    print(f"Row-level metric passages: {len(cleaned_passages)}")


class UnionFind:
    def __init__(self) -> None:
        self.parent: Dict[str, str] = {}

    def find(self, x: str) -> str:
        if x not in self.parent:
            self.parent[x] = x
        if self.parent[x] != x:
            self.parent[x] = self.find(self.parent[x])
        return self.parent[x]

    def union(self, a: str, b: str) -> None:
        ra = self.find(a)
        rb = self.find(b)
        if ra != rb:
            self.parent[rb] = ra


def clean_company_aliases_across_docs(
    passages: List[Dict[str, Any]],
    doc_metadata: List[Dict[str, Any]],
) -> Tuple[List[Dict[str, Any]], Dict[str, List[str]]]:
    uf = UnionFind()
    display_by_norm: Dict[str, str] = {}

    def register_name(name: str) -> Optional[str]:
        name = normalize_space(name)
        if not name:
            return None
        key = normalize_company_key(name)
        if not key:
            return None
        # Prefer the first readable display form we saw.
        display_by_norm.setdefault(key, name)
        uf.find(key)
        return key

    all_records = []
    all_records.extend(passages)
    all_records.extend(doc_metadata)
    for rec in all_records:
        names = rec.get("company", [])
        if isinstance(names, str):
            names = [names]
        keys = [register_name(n) for n in names]
        keys = [k for k in keys if k]
        if len(keys) >= 2:
            first = keys[0]
            for k in keys[1:]:
                uf.union(first, k)

    components: Dict[str, List[str]] = {}
    for key in list(display_by_norm):
        root = uf.find(key)
        components.setdefault(root, []).append(display_by_norm[key])

    # Deduplicate display names while preserving discovery order. Canonical
    # ordering is decided per passage from source_doc_names, not name length.
    clean_components = {}
    for root, names in components.items():
        seen = set()
        cleaned = []
        for name in names:
            k = normalize_company_key(name)
            if k and k not in seen:
                seen.add(k)
                cleaned.append(name)
        clean_components[root] = cleaned

    new_passages = []
    for rec in passages:
        names = rec.get("company", [])
        if isinstance(names, str):
            names = [names]
        keys = [normalize_company_key(n) for n in names if normalize_company_key(n)]
        alias_set = []
        seen = set()

        preferred_names = rec.get("source_doc_names", [])
        if isinstance(preferred_names, str):
            preferred_names = [preferred_names]
        source_name = normalize_space(rec.get("source_doc_name", ""))
        if source_name:
            preferred_names = list(preferred_names) + [source_name]
        for name in preferred_names:
            name = normalize_space(name)
            nk = normalize_company_key(name)
            if nk and nk not in seen:
                seen.add(nk)
                alias_set.append(name)

        for k in keys:
            root = uf.find(k)
            for name in clean_components.get(root, []):
                nk = normalize_company_key(name)
                if nk and nk not in seen:
                    seen.add(nk)
                    alias_set.append(name)
        if not alias_set:
            alias_set = clean_company_names(names)
        new_rec = dict(rec)
        new_rec["company"] = alias_set
        new_passages.append(new_rec)

    return new_passages, clean_components


def main() -> None:
    parser = argparse.ArgumentParser(description="Build Loong Financial row-level metric passages from 10-K financial tables.")
    parser.add_argument("--loong_path", type=str, default=DEFAULT_LOONG_PATH)
    parser.add_argument("--doc_dir", type=str, default=DEFAULT_DOC_DIR)
    parser.add_argument("--output_dir", type=str, default="data/loong_financial")
    parser.add_argument("--start_financial_query", type=int, default=0)
    parser.add_argument("--limit_financial_queries", type=int, default=None)
    parser.add_argument("--base_url", type=str, default=DEFAULT_BASE_URL)
    parser.add_argument("--api_key", type=str, default=DEFAULT_API_KEY)
    parser.add_argument("--llm_model", type=str, default=DEFAULT_LLM_MODEL)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--max_tokens_alias", type=int, default=1024)
    parser.add_argument("--max_tokens_tables", type=int, default=4096)
    parser.add_argument("--retries", type=int, default=3)
    parser.add_argument("--sleep_seconds", type=float, default=2.0)
    parser.add_argument("--disable_thinking", action="store_true")
    parser.add_argument("--chunk_lines", type=int, default=260)
    parser.add_argument("--overlap_lines", type=int, default=35)
    parser.add_argument("--no_llm", action="store_true", help="Use only heuristic fallback; mainly for debugging.")
    parser.add_argument("--no_resume", action="store_true")
    args = parser.parse_args()

    build_loong_financial_passages(
        loong_path=args.loong_path,
        doc_dir=args.doc_dir,
        output_dir=args.output_dir,
        start_financial_query=args.start_financial_query,
        limit_financial_queries=args.limit_financial_queries,
        base_url=args.base_url,
        api_key=args.api_key,
        llm_model=args.llm_model,
        temperature=args.temperature,
        max_tokens_alias=args.max_tokens_alias,
        max_tokens_tables=args.max_tokens_tables,
        retries=args.retries,
        sleep_seconds=args.sleep_seconds,
        disable_thinking=args.disable_thinking,
        chunk_lines=args.chunk_lines,
        overlap_lines=args.overlap_lines,
        use_llm=not args.no_llm,
        resume=not args.no_resume,
    )


if __name__ == "__main__":
    main()
