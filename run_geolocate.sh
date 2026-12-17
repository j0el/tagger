#!/bin/bash
# Landmark geolocation pass for photos without GPS. Waits for the caption backfill to
# finish (they share the GPU and the pass must append to the *new* captions), then runs.
# Resumable: per-asset results live in .geolocate_cache.sqlite3. flock-guarded.
set -euo pipefail
cd /home/jberman/Projects/immich-tagger
exec 201>/tmp/immich_geolocate.lock
flock -n 201 || { echo "$(date) geolocate already running"; exit 0; }
export PATH="/home/jberman/.local/bin:/usr/local/bin:/usr/bin:/bin"
source ./.env
export IMMICH_URL IMMICH_API_KEY

while pgrep -f "run_reprocess_all.sh|immich_caption_and_tag_v2.py" >/dev/null; do
  sleep 300
done

echo "===== $(date) Starting landmark geolocation pass ====="
uv run python geolocate_landmarks.py --workers 2
echo "===== $(date) Finished landmark geolocation pass ====="
