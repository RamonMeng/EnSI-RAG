# EnSI-RAG OOLONG Main-Result Evaluation

This repository provides a complete, configuration-driven, resumable evaluation pipeline for EnSI-RAG on OOLONG-Synth. The recommended workflow has two deliberately separate commands:

1. `03_run_oolong_qa.py` runs QA in strict query order. For each query, it parses that query's context, builds query-local EnSI records, retrieves/aggregates the required metadata, calls the answer LLM, saves the final prediction, and only then moves to the next query. It never scores an answer.
2. `04_score_oolong.py` starts only after QA is complete. It loads the full prediction set and applies the Sliders-compatible evaluation protocol.

This separation prevents evaluation from influencing answer generation and makes the experimental boundary explicit.

Default main-result settings:

- Benchmark: `oolongbench/oolong-synth`
- Split: `test`
- Context length: `262144`, corresponding to the 256K subset
- Record extraction model: `gpt-4.1-mini`
- Answer generation model: `gpt-4.1`
- Non-numeric judge model: `gpt-4.1`
- Numeric answer extractor model: `gpt-4.1`
- Primary metric: Sliders-compatible accuracy
- Per-task metrics: counting, user, and timeline accuracy

> Important: Never commit an API key to Git. Store it in a `.env` file or an environment variable. The example YAML only contains `api_key_env: OPENAI_API_KEY`.

## 1. Exact Definition of Sliders-Compatible Accuracy

The evaluation command does not use ordinary exact match as its primary metric. It reproduces the main-result logic in the official Sliders OOLONG implementation:

1. For non-numeric questions:
   - Use the Sliders `soft_evaluator.prompt`.
   - The LLM judge returns `correct: true` or `correct: false`.
   - The per-question score is 1 or 0.
2. For numeric questions:
   - Use the Sliders `numeric_extractor.prompt` to extract the final integer from the complete predicted answer.
   - Let the absolute error be `d = |gold - predicted|`.
   - The per-question score is `0.75 ** d`.
3. For overall accuracy:
   - Compute the arithmetic mean of all per-question scores.
   - Numeric questions can therefore receive partial credit between 0 and 1.
4. For counting, user, and timeline accuracy:
   - Group rows by `task_group`.
   - Apply exactly the same per-question scoring rules within each group.
   - Compute the arithmetic mean of the scores in that group.

The official Sliders evaluation code also runs a hard judge for every query. This repository does the same by default (`evaluation.run_hard_judge: true`) and writes its result to the per-query trace. The OOLONG primary metric only uses:

- The soft judge for non-numeric questions.
- The deviation-aware score for numeric questions.
- The combined mean across both question types.

All three evaluator templates are vendored verbatim from the public Sliders repository at commit `b66094d`: `soft_evaluator.prompt`, `hard_evaluator.prompt`, and `numeric_extractor.prompt`. The runtime applies Sliders' own message split: the text after `# instruction` becomes the system message and the text after `# input` becomes the user message. This preserves the same effective prompt messages used by Sliders. Exact match is not reported as the main result.

References:

- [Sliders paper](https://arxiv.org/abs/2604.22294)
- [Sliders public repository](https://github.com/stanford-oval/sliders)
- [Official OOLONG experiment driver](https://github.com/stanford-oval/sliders/blob/main/sliders/experiments/oolong.py)

## 2. Repository Layout

```text
.
├── configs/
│   └── oolong_openai.yaml          # Models, API, dataset, and runtime settings
├── ensi_oolong/
│   ├── cli.py                      # CLI and configuration overrides
│   ├── common.py                   # JSONL, date, instance, and label utilities
│   ├── config.py                   # YAML, API key, and path resolution
│   ├── openai_client.py            # OpenAI Responses API wrapper
│   ├── scoring.py                  # Sliders-compatible evaluators and aggregation
│   └── steps.py                    # Query-wise QA and evaluation implementation
├── tests/                          # Offline tests
├── 00_download_oolong_synth.py
├── 01_build_oolong_passages.py
├── 02_build_oolong_records.py
├── 03_run_oolong_qa.py            # Recommended QA command; strict query-wise order
├── 04_score_oolong.py             # Recommended evaluation command
├── auto_oolong_synth_pipeline.py  # Optional two-phase convenience command
└── pyproject.toml
```

## 3. Installation

Python 3.10 or newer is recommended.

```bash
git clone <YOUR_REPOSITORY_URL>
cd ensi-rag-oolong-eval

python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e .
```

On Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -e .
```

To install development and testing dependencies:

```bash
python -m pip install -e ".[dev]"
pytest
ruff check .
```

## 4. Configure the OpenAI API

### Recommended: use a `.env` file

```bash
cp .env.example .env
```

Edit `.env`:

```dotenv
OPENAI_API_KEY=sk-your-real-key
```

The `.env` file is already included in `.gitignore`.

Alternatively, set the key only for the current shell:

```bash
export OPENAI_API_KEY="sk-your-real-key"
```

On Windows PowerShell:

```powershell
$env:OPENAI_API_KEY = "sk-your-real-key"
```

To use a custom OpenAI-compatible endpoint, edit:

```yaml
openai:
  base_url: https://api.openai.com/v1
```

You may also create a private YAML file and set `openai.api_key` directly. This is supported, but the private file must not be committed.

## 5. Configure Models and Runtime Parameters

The main configuration file is `configs/oolong_openai.yaml`.

### 5.1 Select a separate GPT model for each stage

```yaml
models:
  record_extractor:
    model: gpt-4.1-mini
    temperature: 0.0
    reasoning_effort: null
    max_output_tokens: 4096
  answer:
    model: gpt-4.1
    temperature: 0.0
    reasoning_effort: null
    max_output_tokens: 512
  judge:
    model: gpt-4.1
    temperature: 0.0
    reasoning_effort: null
    max_output_tokens: 1024
  numeric_extractor:
    model: gpt-4.1
    temperature: 0.0
    reasoning_effort: null
    max_output_tokens: 128
```

The four model settings are independent:

- `record_extractor` predicts the label of every atomic OOLONG instance.
- `answer` answers the original question from aggregated EnSI metadata.
- `judge` evaluates non-numeric answers with the Sliders soft-evaluation prompt.
- `numeric_extractor` extracts the final integer from numeric answers.

For a reasoning model, a typical configuration is:

```yaml
model: <your-gpt-model-id>
temperature: null
reasoning_effort: medium
```

Not every model supports the same parameters. When changing models, first test a slice of two to five questions.

### 5.2 Batch size and concurrency

```yaml
execution:
  query_order: sequential
  record_batch_size: 24
  record_workers: 4
  evaluation_workers: 4
  application_retries: 2
  resume: true
```

- `query_order`: Must be `sequential`. Query N must have a saved final prediction before Query N+1 begins.
- `record_batch_size`: Number of atomic OOLONG instances included in one extraction request.
- `record_workers`: Maximum concurrent extraction batches inside the current query. It does not permit two different queries to run simultaneously.
- `evaluation_workers`: Maximum concurrent evaluator requests after all QA predictions are complete.
- `application_retries`: Additional attempts when a batch omits an ID or returns an invalid label.
- `resume`: Reuse a completed strict-query-wise prediction and query-local records.

If the API returns HTTP 429 errors:

1. Reduce `record_workers` and `evaluation_workers` to 1 or 2.
2. Keep `openai.max_retries: 5`.
3. Run the same command again. Completed queries will be skipped.

### 5.3 Embedding model path

The shared configuration includes embedding settings:

```yaml
embedding:
  enabled: false
  retrieval_strategy: all_records
  model_path: /path/to/your/embedding/model
  device: cuda
  batch_size: 64
```

OOLONG questions require global aggregation over every atomic instance. Top-k embedding retrieval would discard records and change the statistics required by counting, user, and timeline questions. OOLONG main-result runs therefore require:

```yaml
retrieval_strategy: all_records
```

The embedding `model_path` is retained for configuration consistency with other EnSI-RAG benchmarks and future extensions. The OOLONG main-result pipeline intentionally does not load an embedding model.

## 6. Recommended Two-Command Workflow

Validate the resolved configuration without downloading data or calling the API:

```bash
python 03_run_oolong_qa.py \
  --config configs/oolong_openai.yaml \
  --start 0 \
  --limit 5 \
  --dry-run
```

### Command 1: run QA

Run strict query-wise QA on five questions:

```bash
python 03_run_oolong_qa.py \
  --config configs/oolong_openai.yaml \
  --start 0 \
  --limit 5
```

The runtime order is:

```text
Query 0:
  parse Query 0 context
  -> classify Query 0 atomic instances
  -> build Query 0 EnSI records
  -> aggregate/retrieve Query 0 metadata
  -> call the answer LLM
  -> save Query 0 prediction

Query 1:
  repeat the complete QA sequence

...

After the final query:
  write predictions.jsonl
  -> stop without scoring
```

Even if two rows share the same `context_window_id`, their query-local record files are independent. This costs more extraction calls, but it guarantees that one query's preprocessed artifacts are not reused by another query.

### Command 2: evaluate all predictions

After Command 1 exits successfully, run:

```bash
python 04_score_oolong.py \
  --config configs/oolong_openai.yaml \
  --start 0 \
  --limit 5
```

The evaluation command verifies all of the following before making judge calls:

- `selected_queries.jsonl` exists.
- There is exactly one prediction for every selected query.
- Every prediction was generated by strict query-wise QA.
- The prediction indices match the selected query indices.

It then scores the complete prediction set and writes overall, counting, user, and timeline accuracy. Evaluation requests may run concurrently because they cannot affect already-saved predictions.

### Larger query slices

Run QA for 50 questions beginning at filtered query 20:

```bash
python 03_run_oolong_qa.py \
  --config configs/oolong_openai.yaml \
  --start 20 \
  --limit 50
```

Then evaluate the exact same slice:

```bash
python 04_score_oolong.py \
  --config configs/oolong_openai.yaml \
  --start 20 \
  --limit 50
```

Run QA from filtered query 100 through the end of the dataset:

```bash
python 03_run_oolong_qa.py \
  --config configs/oolong_openai.yaml \
  --start 100 \
  --limit -1
```

Temporarily use one model for all four stages:

```bash
python 03_run_oolong_qa.py \
  --config configs/oolong_openai.yaml \
  --start 0 \
  --limit 20 \
  --model <your-gpt-model-id>

python 04_score_oolong.py \
  --config configs/oolong_openai.yaml \
  --start 0 \
  --limit 20 \
  --model <your-gpt-model-id>
```

For official experiments, record the four model IDs separately in YAML instead of using `--model`. This produces a clearer and more reproducible experiment configuration.

### Optional one-command convenience wrapper

The following command performs the same two phases in order:

```bash
python auto_oolong_synth_pipeline.py \
  --config configs/oolong_openai.yaml \
  --start 0 \
  --limit 5
```

For main-result runs delegated to another person, the explicit two-command workflow is recommended because it creates a clear checkpoint between QA and evaluation.

## 7. Exact Meaning of `--start` and `--limit`

The selection order is:

```text
dataset split
  -> context_len filter
  -> dataset_filter
  -> task_group filter
  -> start
  -> limit
```

For example, with `context_len: 262144`, `start: 20`, and `limit: 50`, the pipeline:

1. Keeps only 256K rows from the test split.
2. Skips the first 20 rows in that filtered sequence.
3. Selects the next 50 rows.

Every selected row retains three indices:

- `source_split_index`: Position in the original split stream.
- `selected_query_index`: Position after dataset, context, and task filters.
- `run_query_index`: Zero-based position inside the current run.

This prevents query identities and artifact names from changing between repeated runs of the same slice.

## 8. Implementation Workflow and Artifacts

### 8.1 QA phase

```bash
python 03_run_oolong_qa.py \
  --config configs/oolong_openai.yaml \
  --start 0 \
  --limit 20
```

For each query, this command:

1. Streams and selects the configured OOLONG slice.
2. Parses only the current query's `context_window_text` into atomic passages.
3. Uses the record-extraction LLM to classify every atomic instance.
4. Validates returned IDs and candidate labels.
5. Writes query-local EnSI records in the form `[entity][oolong_instance][label: value]`.
6. Aggregates label, user, date, and month statistics for the current query.
7. Constructs query-focused metadata and uses all records without top-k removal.
8. Calls the answer LLM and requires a one-line answer in the OOLONG answer format.
9. Saves the prediction.
10. Starts the next query only after the current prediction is safely written.

Outputs:

```text
selected_queries.jsonl
selection_manifest.json
qa_manifest.json
predictions.jsonl
predictions/query_XXXXXX.json
query_runs/query_XXXXXX/context.json
query_runs/query_XXXXXX/passages.jsonl
query_runs/query_XXXXXX/records.jsonl
query_runs/query_XXXXXX/records_manifest.json
```

`qa_manifest.json` records `qa_execution_mode: strict_querywise` and confirms that no scoring occurred in the QA command.

### 8.2 Evaluation phase

```bash
python 04_score_oolong.py \
  --config configs/oolong_openai.yaml \
  --start 0 \
  --limit 20
```

This command:

- Rejects incomplete prediction sets.
- Uses the unmodified Sliders soft and hard LLM evaluator prompts for every query.
- Saves the hard-evaluator result for auditability; it does not contribute to the OOLONG primary metric.
- Uses the soft evaluator result as the score for non-numeric questions.
- Uses the Sliders numeric extractor and `0.75 ** absolute_error` for numeric questions.
- Computes overall combined accuracy.
- Computes counting, user, and timeline accuracy.
- Saves the judge explanation, extracted numeric value, and score trace for every query.

Cached scores are reused only when the predicted answer, gold answer, evaluator model IDs, hard-judge setting, and Sliders prompt source all match.

Outputs:

```text
scored_predictions.jsonl
scores/query_XXXXXX.json
evaluation_manifest.json
metrics.json
metrics.md
```

### 8.3 Low-level diagnostic scripts

`00_download_oolong_synth.py`, `01_build_oolong_passages.py`, and `02_build_oolong_records.py` remain available for inspecting the original stage-wise intermediate representation. They are diagnostic/advanced entry points and are not part of the recommended main-result procedure. In particular, do not run them as a substitute for `03_run_oolong_qa.py` when the experiment requires strict query independence.

## 9. Resume and Partial Reruns

The default configuration uses `execution.resume: true`.

If QA stops after some queries, run the exact same QA command again:

```bash
python 03_run_oolong_qa.py \
  --config configs/oolong_openai.yaml \
  --start 0 \
  --limit 20
```

Completed strict-query-wise predictions are skipped. A query with saved records but no saved prediction resumes from its query-local records and calls the answer model.

After QA completes, evaluation is always a separate command:

```bash
python 04_score_oolong.py \
  --config configs/oolong_openai.yaml \
  --start 0 \
  --limit 20
```

To force QA to recompute every selected query:

```bash
python 03_run_oolong_qa.py \
  --config configs/oolong_openai.yaml \
  --start 0 \
  --limit 20 \
  --no-resume
```

To force evaluation to rerun all judge and numeric-extractor calls:

```bash
python 04_score_oolong.py \
  --config configs/oolong_openai.yaml \
  --start 0 \
  --limit 20 \
  --no-resume
```

Model-change rules:

- If the record-extraction or answer model changes, rerun the QA command and then the evaluation command.
- If only the judge or numeric extractor changes, rerun only the evaluation command. Score-cache signatures automatically invalidate incompatible results.
- To preserve earlier results for model comparison, use a different `paths.work_dir`.

Example with an explicit run directory:

```bash
python 03_run_oolong_qa.py \
  --config configs/oolong_openai.yaml \
  --start 0 \
  --limit 20 \
  --work-dir data/oolong_runs/gpt_model_a_q0_n20
```

## 10. Reading the Final Result

The main fields in `metrics.json` are:

```json
{
  "protocol": "sliders",
  "primary_metric": "accuracy",
  "accuracy": 0.6467,
  "accuracy_percent": 64.67,
  "num_queries": 192,
  "soft_non_numeric": {
    "n": 100,
    "accuracy": 0.7
  },
  "numeric_deviation_aware": {
    "n": 92,
    "accuracy": 0.5887
  },
  "by_task_group": {
    "counting": {
      "n": 150,
      "accuracy": 0.603
    },
    "user": {
      "n": 30,
      "accuracy": 0.8
    },
    "timeline": {
      "n": 12,
      "accuracy": 1.0
    }
  }
}
```

The numbers above only demonstrate the output schema. They are not precomputed experimental results. Use the values generated by your own run.

The generated `metrics.md` file contains a concise table suitable for sharing with collaborators.

## 11. Recommended Main-Result Procedure

Before running the complete evaluation:

1. Run `--limit 2` to verify the API key and model access.
2. Run `--limit 5` and inspect passages, records, predictions, and scores.
3. Run a fixed `--limit 20` slice as a small-sample sanity check.
4. Copy the YAML file to a dated, model-specific experiment configuration.
5. Run the full 256K subset with that frozen configuration.
6. Preserve the config, selection manifest, metrics, and scored predictions.
7. Do not change the judge model partway through a run.
8. Keep the query slice, judge model, and numeric-extractor model identical when comparing answer models.

Full-run commands:

```bash
python 03_run_oolong_qa.py \
  --config configs/oolong_openai.yaml \
  --start 0 \
  --limit -1

python 04_score_oolong.py \
  --config configs/oolong_openai.yaml \
  --start 0 \
  --limit -1
```

## 12. Troubleshooting

### `OpenAI API key not found`

Check the environment:

```bash
python -c "import os; print(bool(os.getenv('OPENAI_API_KEY')))"
```

The command should print `True`. If using `.env`, confirm that the file is in the repository root.

### `No candidate labels inferred`

Inspect the corresponding context task definition and question. Do not manually replace the unlabeled context with the gold-labeled context, because that would introduce label leakage.

### `Extractor omitted or returned invalid labels`

- Reduce `record_batch_size` from 24 to 8 or 12.
- Keep `application_retries: 2`.
- Use a stronger instruction-following extraction model.
- Rerun the same QA command; completed queries are reused.

### HTTP 429 or rate-limit errors

- Reduce the worker counts.
- Keep the same work directory.
- Run the same command again so resume can reuse completed artifacts.

### The selected query slice is not what you expected

Inspect `selection_manifest.json`. The `start` offset is applied after the context, task-group, and dataset filters, not to the unfiltered split.

### One task group is reported as `N/A`

The current slice contains no questions from that task group. Inspect the `task_group` values in `selected_queries.jsonl` or increase the query limit.

### Old results are reused after changing the config

Resume is based on the work directory and per-query artifact files. Use a new work directory for each model configuration, or pass `--no-resume`.

## 13. Reproducibility and Leakage Controls

- Classification input comes only from `context_window_text`.
- `context_window_text_with_labels` is not used for record extraction or answering.
- Every record preserves passage, context, entity, date, and user provenance.
- Records are stored under a query-specific directory and are never reused by a different query.
- Every query preserves the answer prompt, aggregated EnSI metadata, and evaluation trace.
- Evaluation refuses to start until all selected queries have strict-query-wise predictions.
- The selection manifest stores a secret-free configuration snapshot.
- API keys are not written to experiment artifacts.
- Final metrics record all four model IDs.

## 14. OpenAI API Implementation Notes

The pipeline uses the OpenAI Responses API:

- Plain-text answers use `client.responses.create(...)`.
- Extraction, judging, and numeric parsing use `client.responses.parse(...)` with Pydantic schemas.
- Requests use `store=False`.
- SDK retries, timeouts, and the base URL are configured in YAML.
- Each of the four stages has an independent model configuration.

OpenAI documentation:

- [Structured model outputs](https://developers.openai.com/api/docs/guides/structured-outputs)
- [Model catalog](https://developers.openai.com/api/docs/models)
- [Error codes](https://developers.openai.com/api/docs/guides/error-codes)

## 15. Validation

Offline validation does not require an OpenAI API key:

```bash
python -m pip install -e ".[dev]"
pytest
ruff check .
```

The test suite covers:

- OOLONG instance, date, and user parsing.
- Candidate-label extraction.
- Applying `start` and `limit` after filters.
- Source, selected, and run indices.
- Sliders numeric normalization.
- The `0.75 ** absolute_error` scoring rule.
- Overall and counting, user, and timeline aggregation.
- Strict query-by-query call ordering with a fake OpenAI client.
- Separation of QA output from the later batch evaluation phase.
