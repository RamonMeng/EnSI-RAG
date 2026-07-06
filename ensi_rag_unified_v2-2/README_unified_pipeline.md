# EnSI-RAG Loong Unified Pipeline v2

This package implements the meeting decision:

- **Dataset-specific passage building and property/relation/aspect extraction**.
- **One shared retrieval + generation program** for paper, financial, and legal.
- **One shared auto pipeline** controlled by `--dataset_type`.
- Progress bars for passage/record/QA stages where loops are long.
- Automatic exact-match scoring against the gold answer.

## Core schema

Every record follows the same conceptual schema:

```text
[entity][entity_type][property|relation|aspect: value] -> passage_id
```

The index is still only an evidence locator. The final answer is generated from the original retrieved passage text.

## Dataset policies

### Paper

- Passage builder creates:
  - one metadata passage;
  - one coarse body-content passage;
  - one full References/Bibliography passage.
- Record builder creates:
  - title/arXiv/author/contact/content/reference aspects;
  - deterministic `cites` and reverse `cited-by` relations from the References passage.

### Financial

- Passage builder keeps the current row-level design:
  - one financial-statement table row = one passage;
  - table title, table header, years, unit/scale, metric row, and source line metadata are preserved.
- Record builder changes the entity definition:
  - entity = `year + company`, e.g. `2024 Apple Inc.`;
  - entity_type = `financial_statement_year`;
  - association = metric/aspect only, e.g. `net income`;
  - year is still stored as a helper field, but it is no longer part of the association.

### Legal

- Passage builder creates one metadata/content passage per legal document.
- Main indexed signals are metadata: `case`, `sub_case`, `subsub_case`, `combined_case`, `court`, `legal_type`, `number`, `result`, and `metadata`.
- Full content is only a coarse fallback `content` aspect, not paragraph-level indexing.

## Main command

```bash
CUDA_VISIBLE_DEVICES=4 python auto_loong_unified_pipeline.py \
  --dataset_type financial \
  --loong_path ../data/loong.jsonl \
  --doc_dir ../data/doc/financial \
  --work_dir data/loong_financial_unified \
  --start_query 0 \
  --limit_queries 5 \
  --base_url http://localhost:8000/v1 \
  --api_key token-not-needed-for-vllm \
  --llm_model qwen3-32B \
  --embedding_model_path ../../litsearch/qwen3-embedding-8B \
  --disable_thinking \
  --top_k 12
```

Only change `--dataset_type` and the dataset-specific input path:

```bash
# Paper
CUDA_VISIBLE_DEVICES=4 python auto_loong_unified_pipeline.py \
  --dataset_type paper \
  --loong_path ../data/loong.jsonl \
  --doc_dir ../data/doc/paper \
  --work_dir data/loong_paper_unified \
  --start_query 0 \
  --limit_queries 50 \
  --base_url http://localhost:8000/v1 \
  --api_key token-not-needed-for-vllm \
  --llm_model qwen3-32B \
  --embedding_model_path ../../litsearch/qwen3-embedding-8B \
  --disable_thinking

# Legal
CUDA_VISIBLE_DEVICES=4 python auto_loong_unified_pipeline.py \
  --dataset_type legal \
  --loong_path ../data/loong.jsonl \
  --legal_json_path ../data/doc/legal/legal.json \
  --work_dir data/loong_legal_unified \
  --start_query 0 \
  --limit_queries 50 \
  --base_url http://localhost:8000/v1 \
  --api_key token-not-needed-for-vllm \
  --llm_model qwen3-32B \
  --embedding_model_path ../../litsearch/qwen3-embedding-8B \
  --disable_thinking
```

## Outputs

Under `work_dir`:

```text
passages.jsonl
query_passage_map.jsonl
records/records.jsonl
records/index.json
results_qX_Y/query_00000_trace.json
results_qX_Y/summary.jsonl
results_qX_Y/summary.json
```

`summary.json` contains:

```json
{
  "exact_match_count": 0,
  "exact_match_rate": 0.0,
  "raw_exact_match_count": 0,
  "raw_exact_match_rate": 0.0
}
```

`exact_match` uses JSON-aware comparison when both predicted and gold answers can be parsed as JSON. It also reports `raw_exact_match` for strict string identity.

## Legal classification fix

For Loong legal classification prompts, the unified QA runner now detects target labels from the prompt and answers directly from structured legal metadata records (`case`, `sub_case`, `subsub_case`, `combined_case`). This avoids two common EM failures:

1. retrieving only `top_k` records globally for a many-label classification task; and
2. outputting full legal titles when the Loong gold answer expects benchmark labels such as `《判决文书6》`.

The default legal classification output is therefore `《判决文书N》`. Actual full titles remain available in trace metadata and can be added later as an optional output mode if needed.
