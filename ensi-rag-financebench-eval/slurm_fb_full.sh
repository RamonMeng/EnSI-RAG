#!/bin/bash
#SBATCH --account=bebu-dtai-gh
#SBATCH --partition=ghx4
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --time=02:00:00
#SBATCH --job-name=fb-full
#SBATCH --array=0-7
#SBATCH --output=/work/hdd/bebu/jparekh/EnSI-RAG/ensi-rag-financebench-eval/slurm_fb_full_%A_shard%a.log

# Full FinanceBench run: 150 questions in 8 shards of ~19 queries.
# 2h walltime rides the backfill scheduler (empirically starts in minutes on
# this cluster). Each task runs for up to ~100 minutes; if the shard is not
# finished it RESUBMITS ITSELF and the next 2h slot resumes from cache.
#   shards 0-6 -> 19 queries each ([0,19), [19,38), ... [114,133))
#   shard  7   -> queries [133, 150)

set -uo pipefail
cd /work/hdd/bebu/jparekh/EnSI-RAG/ensi-rag-financebench-eval

SHARD_SIZE=19
START=$((SLURM_ARRAY_TASK_ID * SHARD_SIZE))
LIMIT=${SHARD_SIZE}
if [ "${SLURM_ARRAY_TASK_ID}" = "7" ]; then LIMIT=17; fi
CHAIN=${CHAIN:-0}

echo "=== shard ${SLURM_ARRAY_TASK_ID} (chain ${CHAIN}): start=${START} limit=${LIMIT} on $(hostname) ==="
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true

timeout 100m .venv/bin/python auto_financebench_qa_pipeline.py \
  --config configs/financebench_openai.yaml \
  --start "${START}" \
  --limit "${LIMIT}"
rc=$?

if [ "$rc" -ne 0 ]; then
  if [ "$CHAIN" -ge 5 ]; then
    echo "=== shard ${SLURM_ARRAY_TASK_ID} FAILED after ${CHAIN} chained attempts (rc=$rc); not resubmitting ==="
    exit 1
  fi
  echo "=== shard ${SLURM_ARRAY_TASK_ID} incomplete (rc=$rc); resubmitting chain $((CHAIN + 1)) ==="
  sbatch --export=ALL,CHAIN=$((CHAIN + 1)) --array="${SLURM_ARRAY_TASK_ID}" "$0"
  exit 0
fi

echo "=== shard ${SLURM_ARRAY_TASK_ID} QA complete; scoring ==="

.venv/bin/python 03_score_financebench.py \
  --config configs/financebench_openai.yaml \
  --start "${START}" \
  --limit "${LIMIT}"

echo "=== shard ${SLURM_ARRAY_TASK_ID} done ==="
