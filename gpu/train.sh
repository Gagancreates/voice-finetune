#!/bin/bash
# usage: gpu/train.sh 5|10|20|full      from the repo root
# Rerunning resumes from the last checkpoint.
set -euo pipefail
cd "$(dirname "$0")/.."
size=${1:?size: 5, 10, 20 or full}
M=${MANIFESTS:-data/manifests}
OUT=outputs/lora_$size
[ -f "$M/train_$size.jsonl" ] || { echo "no $M/train_$size.jsonl, run scripts/prep.py"; exit 1; }
mkdir -p "$OUT"
sed -e "s#@MODEL@#models/VoxCPM2#; s#@TRAIN@#$M/train_$size.jsonl#; s#@VAL@#$M/val.jsonl#; s#@OUT@#$OUT#" \
  "${CONF:-conf/lora.yaml}" >"$OUT/config.yaml"
PY=${PY:-.venv/bin/python}
VOXCPM=${VOXCPM:-VoxCPM}
for f in "train_$size" val; do "$PY" -m voxcpm.cli validate --sample-rate 48000 --manifest "$M/$f.jsonl"; done
"$PY" "$VOXCPM/scripts/train_voxcpm_finetune.py" --config_path "$OUT/config.yaml"
