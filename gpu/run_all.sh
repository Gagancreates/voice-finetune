#!/bin/bash
# The whole experiment on one GPU: baselines, four LoRAs, samples, scores.
# usage: gpu/run_all.sh [--bakeoff]
set -euo pipefail
cd "$(dirname "$0")/.."
M=${MANIFESTS:-data/manifests}
PY=.venv/bin/python
$PY eval/generate.py zeroshot
if [ "${1:-}" = --bakeoff ]; then
  .venv-qwen/bin/python eval/bakeoff.py qwen
  .venv-zonos/bin/python eval/bakeoff.py zonos
fi
for size in 5 10 20 full; do
  [ -f "$M/train_$size.jsonl" ] || { echo "skip $size: not enough audio"; continue; }
  gpu/train.sh "$size"
  $PY eval/generate.py lora --run "outputs/lora_$size" --limit 6
done
$PY eval/score.py
