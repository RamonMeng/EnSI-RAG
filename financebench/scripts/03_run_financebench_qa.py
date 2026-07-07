#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Run FinanceBench QA with EnSI-RAG retrieval.

Key difference from Loong financial:
- FinanceBench is full-document indexed, not table-only.
- Every query is restricted to exactly one doc_uid from query_manifest.
- Retrieval combines:
  1) record embedding retrieval
  2) direct passage embedding retrieval
  3) lightweight keyword/table-type boosts
"""

import argparse
import json
import os
import re
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
from tqdm import tqdm

from fb_common import (
    Embedder,
    call_chat_completion,
    cosine_scores,
    entity_name,
    extract_json_object,
    load_query_manifest,
    make_dir,
    normalize_space,
    read_jsonl,
    simple_keyword_score,
    write_jsonl,
)


QA_SYSTEM = """You answer FinanceBench questions using only the retrieved passages from the specified filing.
You must not use outside knowledge. Be precise with units, fiscal years, signs, and calculations.
If the retrieved passages are insufficient, say that the answer cannot be determined from the retrieved passages.
"""

QA_PROMPT = """You are answering a FinanceBench question.

Rules:
1. Use only the retrieved passages below.
2. The question is restricted to this one document:
   - company: {company}
   - document: {doc_name}
   - document period: {doc_period}
   - document type: {doc_type}
3. If calculation is needed, show a concise calculation.
4. Preserve the requested unit.
5. Return a concise final answer.
6. Cite supporting passage ids in the justification.

Question:
{question}

Retrieved passages:
{passages}

Return JSON only:
{{
  "answer": "final answer",
  "justification": "brief reasoning with passage ids",
  "used_passage_ids": ["..."]
}}
"""


def load_embeddings(records_dir: Path) -> Tuple[np.ndarray, List[Dict[str, Any]], np.ndarray, List[Dict[str, Any]]]:
    r_emb_path = records_dir / "record_embeddings.npy"
    p_emb_path = records_dir / "passage_embeddings.npy"
    if not r_emb_path.exists() or not p_emb_path.exists():
        raise RuntimeError("Missing embeddings. Run 02_build_financebench_records.py without --skip_embeddings.")

    record_emb = np.load(r_emb_path)
    passage_emb = np.load(p_emb_path)
    record_meta = read_jsonl(records_dir / "record_embedding_meta.jsonl")
    passage_meta = read_jsonl(records_dir / "passage_embedding_meta.jsonl")
    return record_emb, record_meta, passage_emb, passage_meta


def index_by_id(rows: List[Dict[str, Any]], key: str) -> Dict[str, Dict[str, Any]]:
    return {str(r.get(key)): r for r in rows}


def build_query_text(q: Dict[str, Any]) -> str:
    ent = entity_name(q.get("company"), q.get("doc_period"))
    parts = [
        f"Entity: {ent}",
        f"Company: {q.get('company')}",
        f"Document period: {q.get('doc_period')}",
        f"Document type: {q.get('doc_type')}",
        f"Question type: {q.get('question_type')}",
        f"Reasoning: {q.get('question_reasoning')}",
        f"Question: {q.get('question')}",
    ]
    return "\n".join(str(x) for x in parts if x)


def is_metrics_or_numeric(q: Dict[str, Any]) -> bool:
    qt = str(q.get("question_type") or "").lower()
    qr = str(q.get("question_reasoning") or "").lower()
    question = str(q.get("question") or "").lower()
    return (
        "metrics" in qt
        or "numerical" in qr
        or bool(re.search(r"\bfy20\d{2}\b|\bpercent\b|\bamount\b|\bmargin\b|\bcash flow\b|\brevenue\b", question))
    )


def retrieve_for_query(
    q: Dict[str, Any],
    query_emb: np.ndarray,
    records: List[Dict[str, Any]],
    record_emb: np.ndarray,
    record_meta: List[Dict[str, Any]],
    passages: List[Dict[str, Any]],
    passage_emb: np.ndarray,
    passage_meta: List[Dict[str, Any]],
    top_records: int,
    top_passages: int,
    final_top_k: int,
) -> List[Dict[str, Any]]:
    doc_uid = q.get("doc_uid")
    question = q.get("question") or ""
    numeric = is_metrics_or_numeric(q)

    # Candidate record indices restricted to this query's single document.
    rec_indices = [i for i, m in enumerate(record_meta) if m.get("doc_uid") == doc_uid]
    psg_indices = [i for i, m in enumerate(passage_meta) if m.get("doc_uid") == doc_uid]

    passage_by_id = index_by_id(passages, "passage_id")
    record_by_id = index_by_id(records, "record_id")

    candidates: Dict[str, Dict[str, Any]] = {}

    # Record retrieval.
    if rec_indices:
        rec_mat = record_emb[rec_indices]
        scores = cosine_scores(query_emb, rec_mat)
        order = np.argsort(-scores)[: min(top_records, len(rec_indices))]
        for rank, oi in enumerate(order):
            global_i = rec_indices[int(oi)]
            meta = record_meta[global_i]
            rec = record_by_id.get(str(meta.get("record_id")))
            if not rec:
                continue
            psg_id = rec.get("passage_id")
            p = passage_by_id.get(str(psg_id))
            if not p:
                continue
            score = float(scores[int(oi)])
            kw = simple_keyword_score(question, rec.get("record_text") or "")
            boost = 0.0
            if numeric and p.get("passage_type") == "table_row":
                boost += 0.08
            if (not numeric) and p.get("passage_type") == "paragraph":
                boost += 0.03
            final_score = score + 0.12 * kw + boost
            old = candidates.get(psg_id)
            if old is None or final_score > old["score"]:
                candidates[psg_id] = {
                    "passage": p,
                    "score": final_score,
                    "source": "record",
                    "record": rec,
                }

    # Direct passage retrieval.
    if psg_indices:
        psg_mat = passage_emb[psg_indices]
        scores = cosine_scores(query_emb, psg_mat)
        order = np.argsort(-scores)[: min(top_passages, len(psg_indices))]
        for oi in order:
            global_i = psg_indices[int(oi)]
            meta = passage_meta[global_i]
            psg_id = meta.get("passage_id")
            p = passage_by_id.get(str(psg_id))
            if not p:
                continue
            score = float(scores[int(oi)])
            kw = simple_keyword_score(question, p.get("text") or "")
            boost = 0.0
            if numeric and p.get("passage_type") == "table_row":
                boost += 0.08
            if (not numeric) and p.get("passage_type") == "paragraph":
                boost += 0.03
            final_score = score + 0.12 * kw + boost
            old = candidates.get(psg_id)
            if old is None or final_score > old["score"]:
                candidates[psg_id] = {
                    "passage": p,
                    "score": final_score,
                    "source": "passage",
                    "record": None,
                }

    ranked = sorted(candidates.values(), key=lambda x: x["score"], reverse=True)
    return ranked[:final_top_k]


def format_passages(cands: List[Dict[str, Any]], max_chars_per_passage: int) -> str:
    blocks: List[str] = []
    for i, c in enumerate(cands, start=1):
        p = c["passage"]
        text = p.get("text") or ""
        if len(text) > max_chars_per_passage:
            text = text[:max_chars_per_passage] + " ... [truncated]"
        rec = c.get("record")
        rec_info = ""
        if rec:
            rec_info = f"\nMatched record: {rec.get('kind')} | {rec.get('aspect')} | {rec.get('value')}"
        blocks.append(
            f"[{i}] passage_id={p.get('passage_id')} "
            f"page={p.get('page')} type={p.get('passage_type')} score={c['score']:.4f}"
            f"{rec_info}\n{text}"
        )
    return "\n\n---\n\n".join(blocks)


def answer_one_query(
    q: Dict[str, Any],
    cands: List[Dict[str, Any]],
    args: argparse.Namespace,
) -> Dict[str, Any]:
    passage_text = format_passages(cands, max_chars_per_passage=args.max_chars_per_passage)
    prompt = QA_PROMPT.format(
        company=q.get("company"),
        doc_name=q.get("doc_name"),
        doc_period=q.get("doc_period"),
        doc_type=q.get("doc_type"),
        question=q.get("question"),
        passages=passage_text,
    )
    raw = call_chat_completion(
        prompt=prompt,
        system=QA_SYSTEM,
        base_url=args.base_url,
        api_key=args.api_key,
        model=args.llm_model,
        temperature=args.temperature,
        max_tokens=args.max_tokens_answer,
        retries=args.retries,
        sleep_seconds=args.sleep_seconds,
        disable_thinking=args.disable_thinking,
    )
    obj = extract_json_object(raw)
    if not isinstance(obj, dict):
        obj = {
            "answer": raw.strip(),
            "justification": "Model did not return valid JSON.",
            "used_passage_ids": [],
        }
    return obj


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", type=str, default="data")
    ap.add_argument("--records_dir", type=str, default=None)
    ap.add_argument("--results_dir", type=str, default=None)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--financebench_id", type=str, default=None)

    ap.add_argument("--top_records", type=int, default=40)
    ap.add_argument("--top_passages", type=int, default=40)
    ap.add_argument("--final_top_k", type=int, default=12)
    ap.add_argument("--max_chars_per_passage", type=int, default=3000)

    ap.add_argument("--embedding_model_path", type=str, default="../../litsearch/qwen3-embedding-8B")
    ap.add_argument("--embedding_batch_size", type=int, default=16)
    ap.add_argument("--embedding_device", type=str, default=None)

    ap.add_argument("--base_url", type=str, default="http://localhost:8000/v1")
    ap.add_argument("--api_key", type=str, default=os.environ.get("OPENAI_API_KEY", "EMPTY"))
    ap.add_argument("--llm_model", type=str, default="qwen3-32B")
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--max_tokens_answer", type=int, default=1200)
    ap.add_argument("--retries", type=int, default=3)
    ap.add_argument("--sleep_seconds", type=float, default=0.5)
    ap.add_argument("--disable_thinking", action="store_true")

    ap.add_argument("--skip_existing", action="store_true")
    args = ap.parse_args()

    data_dir = Path(args.data_dir)
    records_dir = Path(args.records_dir) if args.records_dir else data_dir / "records"
    results_dir = Path(args.results_dir) if args.results_dir else data_dir / "results"
    trace_dir = results_dir / "traces"
    make_dir(trace_dir)

    queries = load_query_manifest(data_dir)
    if args.financebench_id:
        queries = [q for q in queries if str(q.get("financebench_id")) == args.financebench_id]
    else:
        end = None if args.limit is None else args.start + args.limit
        queries = queries[args.start:end]

    passages = read_jsonl(records_dir / "passages_used_for_records.jsonl")
    if not passages:
        passages = read_jsonl(data_dir / "passages" / "passages.jsonl")
    records = read_jsonl(records_dir / "records.jsonl")
    record_emb, record_meta, passage_emb, passage_meta = load_embeddings(records_dir)

    embedder = Embedder(
        model_path=args.embedding_model_path,
        batch_size=args.embedding_batch_size,
        normalize_embeddings=True,
        device=args.embedding_device or None,
    )

    predictions: List[Dict[str, Any]] = []
    pred_path = results_dir / "predictions.jsonl"

    for q in tqdm(queries, desc="FinanceBench QA"):
        financebench_id = q.get("financebench_id")
        trace_path = trace_dir / f"{q.get('row_index', financebench_id)}_{financebench_id}.json"

        if args.skip_existing and trace_path.exists():
            existing = json.loads(trace_path.read_text(encoding="utf-8"))
            predictions.append(existing)
            continue

        q_text = build_query_text(q)
        q_emb = embedder.encode([q_text])[0]

        cands = retrieve_for_query(
            q=q,
            query_emb=q_emb,
            records=records,
            record_emb=record_emb,
            record_meta=record_meta,
            passages=passages,
            passage_emb=passage_emb,
            passage_meta=passage_meta,
            top_records=args.top_records,
            top_passages=args.top_passages,
            final_top_k=args.final_top_k,
        )

        ans = answer_one_query(q, cands, args)

        result = {
            "row_index": q.get("row_index"),
            "financebench_id": financebench_id,
            "company": q.get("company"),
            "doc_uid": q.get("doc_uid"),
            "doc_name": q.get("doc_name"),
            "doc_period": q.get("doc_period"),
            "question_type": q.get("question_type"),
            "question_reasoning": q.get("question_reasoning"),
            "question": q.get("question"),
            "gold_answer": q.get("answer"),
            "gold_justification": q.get("justification"),
            "prediction": ans.get("answer", ""),
            "prediction_justification": ans.get("justification", ""),
            "used_passage_ids": ans.get("used_passage_ids", []),
            "retrieved_passages": [
                {
                    "rank": i + 1,
                    "score": c["score"],
                    "source": c["source"],
                    "passage_id": c["passage"].get("passage_id"),
                    "page": c["passage"].get("page"),
                    "passage_type": c["passage"].get("passage_type"),
                    "text": c["passage"].get("text"),
                    "matched_record": c.get("record"),
                }
                for i, c in enumerate(cands)
            ],
        }
        trace_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
        predictions.append(result)

    write_jsonl(pred_path, predictions)
    print(f"Done. Predictions: {pred_path}")


if __name__ == "__main__":
    main()
