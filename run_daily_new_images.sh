#!/bin/bash
set -euo pipefail

cd /home/jberman/Projects/immich-tagger

export PATH="/home/jberman/.local/bin:/usr/local/bin:/usr/bin:/bin"

# Load Immich credentials into environment for the Python script
source "$(dirname "$0")/.env"
export IMMICH_URL IMMICH_API_KEY

echo "===== $(date) Starting daily Immich caption/tag run ====="

source ./keep_immich_awake.sh

uv run python immich_caption_and_tag_v2.py \
  --labels-file labels_curated_hierarchical.txt \
  --taxonomy-map labels_taxonomy_map.csv \
  --db-path .immich_tagger_v2_cache.sqlite3 \
  --vlm-model qwen3vl:32b \
  --vlm-url http://localhost:8082 --vlm-api openai --vlm-workers 1 \
  "$@"

echo "===== $(date) Finished daily Immich caption/tag run ====="
