#!/usr/bin/env bash
# Train + evaluate the reported ~4.1M-parameter DCSLM (CPU).
#
#   bash scripts/train_dcslm.sh                 # seed 0 -> dcslm/out/ckpt.pt
#   SEED=1 OUT=dcslm/out_seed1 bash scripts/train_dcslm.sh
#   EVAL=0 bash scripts/train_dcslm.sh          # train only
#
# Architecture (docs/paper/dcslm-architecture.md §3, model card): 6 layers x 256
# wide, 8 query / 2 KV heads, context 160, char-level vocab (75 chars on the
# 40k corpus) -> 4.13M non-embedding / 4.15M total parameters. NOTE: the
# scratch.train defaults (6 x 192, 6 heads, context 128) build the ~2.4M
# TinyShakespeare demo model, not DCSLM, so the flags below are required.
# Optimizer settings are the scratch.train defaults (AdamW lr 3e-3, cosine,
# batch 32, 4 threads), 5,000 iterations.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD:$PWD/python"
PY="${PYTHON:-python3}"
SEED="${SEED:-0}"
OUT="${OUT:-dcslm/out}"
EVAL="${EVAL:-1}"

[ -f dcslm/data/corpus.txt ] || "$PY" -m dcslm.gen_corpus --n 40000 --seed 0

"$PY" -m scratch.train --data dcslm/data/corpus.txt --out "$OUT" \
  --iters 5000 --n-layer 6 --n-head 8 --n-kv-head 2 --n-embd 256 --block-size 160 \
  --seed "$SEED"

if [ "$EVAL" = "1" ]; then
  # Same harness settings as the committed run manifests (max_steps 6, temperature 0).
  # Results land in results/<OUT with / -> __>__ckpt.pt/scratch_{scratch,ood}/run.json.
  "$PY" -m bench.harness --backend scratch --model "$OUT/ckpt.pt" --max-steps 6 --tag scratch
  "$PY" -m bench.harness --backend scratch --model "$OUT/ckpt.pt" --max-steps 6 --tag ood \
    --tasks-dir bench/tasks_ood
fi
