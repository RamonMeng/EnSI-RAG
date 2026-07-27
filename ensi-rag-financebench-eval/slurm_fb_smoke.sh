#!/bin/bash
#SBATCH --account=bebu-dtai-gh
#SBATCH --partition=ghx4
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --time=02:00:00
#SBATCH --job-name=fb-smoke
#SBATCH --output=/work/hdd/bebu/jparekh/EnSI-RAG/ensi-rag-financebench-eval/slurm_fb_smoke_%j.log

set -euo pipefail
cd /work/hdd/bebu/jparekh/EnSI-RAG/ensi-rag-financebench-eval

nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true

.venv/bin/python auto_financebench_qa_pipeline.py \
  --config configs/financebench_openai.yaml \
  --start 0 \
  --limit 2
