# EnSI-RAG Reproducibility Code Supplement

This anonymous code supplement contains the preprocessing, indexing,
retrieval, answer-generation, and evaluation scripts used for the EnSI-RAG
experiments on Loong and Oolong-Synth. The submitted paper does not evaluate
on Oolong-Real.

## 1. Package Structure

The final archive should use the following layout:

```text
EnSI-RAG-Code/
├── README.md
├── requirements.txt
├── loong/
│   ├── auto_loong_unified_pipeline.py
│   ├── loong_level_sampling.py
│   ├── build_loong_financial_passages.py
│   ├── build_loong_financial_records.py
│   ├── build_loong_legal_passages.py
│   ├── build_loong_legal_records.py
│   ├── build_loong_paper_passages.py
│   ├── build_loong_paper_records.py
│   └── run_loong_unified_qa.py
└── oolong_synth/
    ├── oolong_common.py
    ├── auto_oolong_synth_pipeline.py
    ├── 00_download_oolong_synth.py
    ├── 01_build_oolong_passages.py
    ├── 02_build_oolong_records.py
    ├── 03_run_oolong_qa.py
    ├── 04_score_oolong.py
    └── 05_evaluate_oolong_sliders.py
```

`loong_level_sampling.py` must be placed in the same directory as the Loong
pipeline scripts because the passage builders and unified entry point import
it directly.

## 2. Environment

Python 3.10 or later is required. Create a clean environment and install the
dependencies:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

The required Python packages are:

```text
openai
datasets
tqdm
numpy
torch
sentence-transformers
python-dateutil
matplotlib
```

The accompanying `requirements.txt` records the package constraints needed
to run the submitted code.

Set the OpenAI credentials through environment variables. Do not place an API
key in any source file:

```bash
export OPENAI_API_KEY="YOUR_API_KEY"
export OPENAI_BASE_URL="https://api.openai.com/v1"
```

The main experiments use:

```bash
export LOONG_PREPROCESS_MODEL="gpt-4.1-mini"
export LOONG_QA_MODEL="gpt-4.1"
export OOLONG_PREPROCESS_MODEL="gpt-4.1-mini"
export OOLONG_QA_MODEL="gpt-4.1"
export OOLONG_EVAL_MODEL="gpt-4.1"
```

All OpenAI API calls use temperature 0. Loong retrieval uses the local
`octen-embedding-8B` model and Top-12 retrieval. Oolong-Synth instead selects
records deterministically by `context_window_id`, followed by query-focused
metadata aggregation; the Oolong-Synth scripts do not instantiate an
embedding model.

## 3. Loong

### 3.1 Data Layout

Obtain Loong from its official benchmark distribution and arrange the files
as follows:

```text
data/
├── loong.jsonl
└── doc/
    ├── financial/
    ├── paper/
    └── legal/
        └── legal.json
```

The four evaluated Loong subsets are independently sampled with seed 42.
Finite subsets use stratified sampling over difficulty Levels 1--4 with the
target proportions 40/30/20/10. The evaluated subset sizes are:

| Domain | Language | Number of questions |
|---|---:|---:|
| Paper | English | 35 |
| Financial | English | 32 |
| Financial | Chinese | 50 |
| Legal | Chinese | 60 |

The commands below reproduce the sampling and model configurations used in
the submitted experiments. Replace `/path/to/octen-embedding-8B` with the
local model directory.

### 3.2 Paper

```bash
cd loong

python auto_loong_unified_pipeline.py \
  --dataset_type paper \
  --loong_path ../data/loong.jsonl \
  --doc_dir ../data/doc/paper \
  --work_dir data/loong_paper_seed42 \
  --start_query 0 \
  --limit_queries 35 \
  --query_selection stratified \
  --sampling_seed 42 \
  --preprocess_model gpt-4.1-mini \
  --qa_model gpt-4.1 \
  --temperature 0 \
  --use_llm_reference_extraction \
  --embedding_model_path /path/to/octen-embedding-8B \
  --top_k 12
```

### 3.3 English Financial

```bash
python auto_loong_unified_pipeline.py \
  --dataset_type financial \
  --language en \
  --loong_path ../data/loong.jsonl \
  --doc_dir ../data/doc/financial \
  --work_dir data/loong_financial_en_seed42 \
  --start_query 0 \
  --limit_queries 32 \
  --query_selection stratified \
  --sampling_seed 42 \
  --preprocess_model gpt-4.1-mini \
  --qa_model gpt-4.1 \
  --temperature 0 \
  --embedding_model_path /path/to/octen-embedding-8B \
  --top_k 12
```

### 3.4 Chinese Financial

```bash
python auto_loong_unified_pipeline.py \
  --dataset_type financial \
  --language zh \
  --loong_path ../data/loong.jsonl \
  --doc_dir ../data/doc/financial \
  --work_dir data/loong_financial_zh_seed42 \
  --start_query 0 \
  --limit_queries 50 \
  --query_selection stratified \
  --sampling_seed 42 \
  --preprocess_model gpt-4.1-mini \
  --qa_model gpt-4.1 \
  --temperature 0 \
  --embedding_model_path /path/to/octen-embedding-8B \
  --top_k 12
```

### 3.5 Legal

```bash
python auto_loong_unified_pipeline.py \
  --dataset_type legal \
  --loong_path ../data/loong.jsonl \
  --legal_json_path ../data/doc/legal/legal.json \
  --work_dir data/loong_legal_seed42 \
  --start_query 0 \
  --limit_queries 60 \
  --query_selection stratified \
  --sampling_seed 42 \
  --qa_model gpt-4.1 \
  --temperature 0 \
  --embedding_model_path /path/to/octen-embedding-8B \
  --top_k 12
```

Legal passage and record construction is deterministic and does not use an
LLM. The API is used for retrieval planning and final-answer generation.

### 3.6 Official Loong Evaluation

The exact-match values written by `run_loong_unified_qa.py` are diagnostic
only. They are **not** the Loong accuracy reported in the paper.

To obtain the reported Loong results, evaluate the generated answers using
the official Loong evaluation implementation distributed with the benchmark.
Use the official Loong rubric and input format without modifying the
evaluator prompt or scoring logic. The official framework evaluates answer
accuracy, hallucination, and completeness and assigns each answer a score
from 1 to 100. The reported Loong accuracy is the arithmetic mean of the
official per-question scores over the evaluated questions.

For every domain, the EnSI-RAG prediction is stored in the `final_answer`
field of the corresponding result trace and in the generated
`summary.jsonl`. Preserve the original Loong question identifier when
converting these predictions to the official evaluator's required input
format. Do not use the diagnostic `exact_match_rate` from the pipeline as the
paper result.

## 4. Oolong-Synth

### 4.1 Evaluated Slice

The submitted experiments use **Oolong-Synth only**; Oolong-Real is not
evaluated. The evaluated slice is constructed deterministically:

1. use the official Oolong-Synth `test` split;
2. retain questions with `context_len = 262144`;
3. preserve the public dataset order; and
4. select the first 192 eligible questions.

No random seed is required for this selection. The downloader and evaluator
both verify the requested slice size, so a changed or incomplete dataset
stream cannot silently produce a reported score.

### 4.2 End-to-End Run

From the `oolong_synth` directory, run:

```bash
python auto_oolong_synth_pipeline.py \
  --work_dir data/oolong_synth_test_256k \
  --split test \
  --start 0 \
  --limit 192 \
  --min_context_len 262144 \
  --max_context_len 262144 \
  --expected_query_count 192 \
  --preprocess_model gpt-4.1-mini \
  --qa_model gpt-4.1 \
  --batch_size 20 \
  --max_tokens_record 4096 \
  --max_tokens_answer 256
```

This command streams the selected public Oolong-Synth examples, constructs
atomic passages and structured records, and generates one answer for every
selected question. It writes the QA results to:

```text
data/oolong_synth_test_256k/results_q0_192/summary.jsonl
```

### 4.3 Main Oolong-Synth Evaluation

`04_score_oolong.py` is retained only as a legacy diagnostic scorer. The
Oolong-Synth number reported in the paper is produced by
`05_evaluate_oolong_sliders.py`, which applies the same public evaluation
protocol used for the baseline results and generates the Counting, User, and
Timeline breakdown.

Run:

```bash
python 05_evaluate_oolong_sliders.py \
  --summary data/oolong_synth_test_256k/results_q0_192/summary.jsonl \
  --queries data/oolong_synth_test_256k/selected_queries.jsonl \
  --output_dir data/oolong_synth_test_256k/results_q0_192/sliders_evaluation \
  --judge_model gpt-4.1 \
  --workers 4 \
  --require_paper_slice
```

The principal outputs are:

```text
sliders_evaluation/
├── evaluations.jsonl
├── metrics.json
├── category_metrics.csv
├── oolong_sliders_breakdown.pdf
└── oolong_sliders_breakdown.png
```

`--require_paper_slice` must be retained. It verifies that evaluation uses
exactly 192 test questions at `context_len = 262144` and that the full
question context is available.

## 5. Reproducibility Notes

- Each reported EnSI-RAG result is obtained from one complete run of the
  corresponding configuration.
- The experiments do not report across-run standard deviations or
  statistical significance tests.
- Preprocessing and query-answering outputs are written incrementally.
  Existing results may be resumed with the relevant `--skip_existing`
  option.
- Model outputs can still vary when a hosted API changes its backend despite
  fixed prompts and temperature 0.
- API keys, generated caches, downloaded benchmark documents, model weights,
  and local execution logs must not be included in the anonymous archive.

## 6. Expected Archive Contents

Before submission, confirm that:

- every Python file listed in Section 1 is included;
- `loong_level_sampling.py` is present;
- `requirements.txt` contains pinned versions from the actual environment;
- no API keys, user names, email addresses, local absolute paths, or
  identifying repository URLs are present;
- no `.DS_Store`, `__pycache__`, model weights, or generated result caches are
  included; and
- the archive can be extracted and the commands above can be invoked from a
  clean environment.
