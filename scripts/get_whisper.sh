#!/bin/bash
# Download Whisper large-v3 (3.1 GB) in parallel chunks and verify its SHA-256.
# Safe to rerun: finished chunks are kept.
set -euo pipefail
cd "$(dirname "$0")/.."
URL=https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-large-v3.bin
SHA=64d182b440b98d5203c4f9bd541544d84c605196c4f7b845dfa11fb23594d1e2
OUT=models/ggml-large-v3.bin
export URL CHUNK=$((32 * 1024 * 1024))
[ -f "$OUT" ] && { echo "already have $OUT"; exit 0; }
mkdir -p models/parts
size=$(curl -sIL -m 30 "$URL" | tr -d '\r' | awk 'tolower($1)=="x-linked-size:"{print $2}')
export SIZE=${size:?could not read file size}
n=$(((SIZE + CHUNK - 1) / CHUNK))

fetch() {
  local a=$(($1 * CHUNK)) b=$((($1 + 1) * CHUNK - 1)) f
  f=models/parts/$(printf %04d "$1")
  [ "$b" -ge "$SIZE" ] && b=$((SIZE - 1))
  [ -f "$f" ] && return 0
  curl -fsSL --retry 5 --retry-all-errors --speed-limit 1000 --speed-time 60 \
    -r "$a-$b" -o "$f.tmp" "$URL"
  [ "$(wc -c <"$f.tmp")" -eq $((b - a + 1)) ] && mv "$f.tmp" "$f"
}
export -f fetch
seq 0 $((n - 1)) | xargs -P 8 -I{} bash -c 'fetch {}'

[ "$(ls models/parts | grep -cE '^[0-9]{4}$')" -eq "$n" ] || { echo "chunks missing, rerun"; exit 1; }
cat models/parts/[0-9][0-9][0-9][0-9] >"$OUT.part"
got=$(shasum -a 256 "$OUT.part" | cut -d' ' -f1)
[ "$got" = "$SHA" ] || { echo "checksum mismatch: $got"; exit 1; }
mv "$OUT.part" "$OUT"
rm -r models/parts
echo "verified $OUT"
