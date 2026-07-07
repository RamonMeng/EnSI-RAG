# FinanceBench EnSI-RAG Pipeline

This package contains the FinanceBench version of the EnSI-RAG pipeline.

Core design:
- FinanceBench must index the full filing, not only financial tables.
- Passage splitting:
  - natural paragraph -> one passage
  - table row + table header + table metadata -> one passage
- Fixed entity rule:
  - `entity = doc_period + company`
  - `entity_type = company`
- Every query is restricted to exactly one document via `doc_uid` from `query_manifest.jsonl`.
- The pipeline does not use `evidence_text` or `evidence_text_full_page` as retrieval corpus.

## 0. Put scripts in the FinanceBench folder

Expected directory:

```text
/shared/data3/xuanyum2/FinanceBench/
  scripts/
    00_download_convert_financebench_pdfs_to_md.py
    01_build_financebench_passages.py
    02_build_financebench_records.py
    03_run_financebench_qa.py
    04_eval_financebench.py
    auto_financebench_pipeline.py
    fb_common.py
  data/
    manifests/
      query_manifest.jsonl
      doc_manifest.jsonl
    md/
      *.md
```

## 1. Install dependencies

```bash
cd /shared/data3/xuanyum2/FinanceBench
pip install -U datasets requests tqdm pymupdf pymupdf4llm sentence-transformers numpy
```

## 2. Download PDFs and convert to Markdown

Use the previous script:

```bash
python scripts/00_download_convert_financebench_pdfs_to_md.py \
  --out_dir data \
  --split train \
  --limit 150
```

## 3. Build passages

```bash
python scripts/01_build_financebench_passages.py \
  --data_dir data \
  --overwrite
```

Output:

```text
data/passages/passages.jsonl
data/passages/by_doc/<doc_uid>_passages.jsonl
data/manifests/passage_manifest.jsonl
```

## 4. Build records and embeddings

Recommended full run:

```bash
CUDA_VISIBLE_DEVICES=4 python scripts/02_build_financebench_records.py \
  --data_dir data \
  --base_url http://localhost:8000/v1 \
  --api_key EMPTY \
  --llm_model qwen3-32B \
  --disable_thinking \
  --embedding_model_path ../../litsearch/qwen3-embedding-8B \
  --embedding_batch_size 16
```

Fast debug without LLM extraction:

```bash
CUDA_VISIBLE_DEVICES=4 python scripts/02_build_financebench_records.py \
  --data_dir data \
  --no_llm \
  --embedding_model_path ../../litsearch/qwen3-embedding-8B \
  --embedding_batch_size 16
```

Output:

```text
data/records/records.jsonl
data/records/passages_used_for_records.jsonl
data/records/record_embeddings.npy
data/records/record_embedding_meta.jsonl
data/records/passage_embeddings.npy
data/records/passage_embedding_meta.jsonl
```

## 5. Run QA

Run first 20 queries:

```bash
CUDA_VISIBLE_DEVICES=4 python scripts/03_run_financebench_qa.py \
  --data_dir data \
  --start 0 \
  --limit 20 \
  --base_url http://localhost:8000/v1 \
  --api_key EMPTY \
  --llm_model qwen3-32B \
  --disable_thinking \
  --embedding_model_path ../../litsearch/qwen3-embedding-8B \
  --embedding_batch_size 16
```

Run all 150:

```bash
CUDA_VISIBLE_DEVICES=4 python scripts/03_run_financebench_qa.py \
  --data_dir data \
  --start 0 \
  --limit 150 \
  --base_url http://localhost:8000/v1 \
  --api_key EMPTY \
  --llm_model qwen3-32B \
  --disable_thinking \
  --embedding_model_path ../../litsearch/qwen3-embedding-8B \
  --embedding_batch_size 16
```

Output:

```text
data/results/predictions.jsonl
data/results/traces/*.json
```

## 6. Judge/evaluate

```bash
python scripts/04_eval_financebench.py \
  --predictions_path data/results/predictions.jsonl \
  --out_dir data/results \
  --base_url http://localhost:8000/v1 \
  --api_key EMPTY \
  --judge_model qwen3-32B \
  --disable_thinking
```

## 7. One-command run

After PDF-to-MD is done:

```bash
CUDA_VISIBLE_DEVICES=4 python scripts/auto_financebench_pipeline.py \
  --data_dir data \
  --start 0 \
  --limit 150 \
  --base_url http://localhost:8000/v1 \
  --api_key EMPTY \
  --llm_model qwen3-32B \
  --disable_thinking \
  --embedding_model_path ../../litsearch/qwen3-embedding-8B \
  --embedding_batch_size 16 \
  --run_eval
```

## Notes

1. Passage building is deterministic, not LLM-based. This is intentional because the rule is fixed:
   paragraph = passage; table row = passage. It is cheaper and more reproducible than asking an LLM
   to do the same split.
2. Record building uses LLM for paragraphs and deterministic extraction for table rows.
3. QA retrieval always filters by `doc_uid`, so the model only answers from the specific document
   attached to each FinanceBench query.
4. `evidence_text`, `evidence`, and `evidence_full_page` are only for evaluation/debugging, not for corpus construction.
