# Immich Auto-Tagger (v2)

Automatic AI captions and hierarchical tags for a self-hosted [Immich](https://immich.app)
photo library, written entirely through the Immich HTTP API — no sidecar files, no direct
filesystem access to the library.

For each asset the pipeline:

1. downloads the Immich preview thumbnail — falling back to the original file when Immich
   has no generated thumbnail (for videos, e.g. MVIMG motion-photo clips, a first frame is
   extracted locally with `ffmpeg`; assets with no obtainable pixels are skipped, counted
   as `skipped_no_media`, not errors),
2. runs SigLIP zero-shot classification against a curated list of ~330 candidate labels,
3. maps the winning labels into a hierarchical taxonomy and assigns them as `ai:`-prefixed
   Immich tags (creating parent tags as needed, so Immich shows a browsable tree),
4. generates a one-sentence caption with a local Qwen3-VL vision-language model — with the
   names of people Immich face recognition has already identified injected into the prompt,
   so captions say "Joel and Sam at the beach" instead of "two people at the beach",
5. writes the tags and the caption (asset description) back via the API.

Human-created tags are never touched: incremental runs only *add* tags, and reprocess runs
remove/replace only tags whose value starts with `ai:`. Existing descriptions are kept unless
`--reprocess-captions` is passed. Exception: assets whose filename starts with
`Gemini_Generated_Image` (their exported description is junk) are always re-captioned and their
old `ai:` tags replaced whenever they are processed.

Results are checkpointed in a local SQLite cache keyed by a **model signature** (a hash of the
models, labels, taxonomy, and thresholds), so interrupted runs resume where they left off and
repeat runs are cheap.

## Master directory

Everything current lives at the top level. Each Python file carries a docstring describing its role.

### Core pipeline

| File | Purpose |
| --- | --- |
| `immich_caption_and_tag_v2.py` | Main program: asset selection, SigLIP tagging, VLM captioning, API writes, SQLite cache. The canonical entry point. |
| `immich_api.py` | Immich HTTP API client: asset search, thumbnails, tag CRUD (with hierarchy creation), description updates, retry logic. Also provides `.env` loading. |
| `vlm_backend.py` | VLM caption client. Speaks either the Ollama API or the OpenAI-compatible API (used with llama-server). Holds the default caption prompt. |
| `labels_curated_hierarchical.txt` | The 330 curated candidate labels SigLIP scores each image against. Grouped by commented sections (People, Events, Nature, ...). |
| `labels_taxonomy_map.csv` | Maps each candidate label to one or more hierarchical tag paths (e.g. `boat → Water/Marine/Boat|Transportation/Boat`). |

### Run scripts and monitoring

| File | Purpose |
| --- | --- |
| `run_daily_new_images.sh` | Incremental run: processes assets created since the last run. This is the nightly cron job. |
| `run_reprocess_all.sh` | Full-library job: incremental pass first, then a `--reprocess-all --reprocess-captions` backfill. flock-guarded so overlapping invocations no-op. Used for the initial backfill and for re-tagging after taxonomy/model changes. |
| `health_snapshot.py` | One-line hourly system snapshot (temps, memory, PSI pressure, GPU busy, images tagged total/last-hour), cron-run at :05, appends to `logs/health.log`. Stdlib-only. |
| `geolocate_landmarks.py`, `run_geolocate.sh` | Landmark geolocation for photos without GPS (see below). |
| `reapply_landmarks.py` | Restores `*Likely location:` notes after a recaption. |
| `checkpoint_cache.py` | Hourly copy of both SQLite caches to `~/backups/cache-checkpoints/` (keeps 48). |
| `keep_immich_awake.sh` | Sourced by the run scripts to stop the idle gate shutting Immich down mid-job. |
| `deploy/` | llama-vlm unit, crontab copy and container watchdog. |

### Utilities

| File | Purpose |
| --- | --- |
| `generate_taxonomy.py` | Regenerates the two taxonomy files from the library's own captions: `extract` mines noun candidates into an editable frequency-ordered list, `build` turns the edited list into `labels_curated_hierarchical.txt` + `labels_taxonomy_map.csv` via the local llama-server. See "Where the two files come from". |
| `demo_comparison.py` | Compares existing Immich captions/tags vs what the pipeline would produce for N random assets. Useful before committing to a full reprocess. |
| `timing_test.py` | VLM benchmark: captions the same N images and reports seconds/image and tokens/second. Useful when tuning server flags or trying a different model. |
| `random_caption_pdf.py` | Contact-sheet PDF of N random images with their captions, 3×3 grid per letter page: `uv run python random_caption_pdf.py 30 sample.pdf`. Read-only spot-check of caption quality. `--tag` restricts to assets carrying a tag, given either as a full hierarchical value (`ai:water/marine/boat`) or just the leaf concept (`bird`), which resolves against all tags and must match exactly one. Repeatable; assets must carry every tag given. |

### Project files

| File | Purpose |
| --- | --- |
| `pyproject.toml`, `uv.lock` | Python dependencies, managed with `uv`. |
| `.env` | `IMMICH_URL` and `IMMICH_API_KEY` (not committed). |
| `.immich_tagger_v2_cache.sqlite3` | SQLite cache: per-asset results + the incremental last-run bookmark (not committed). |
| `logs/` | Run logs (`daily_new_images.log`, `reprocess_all.log`, `health.log`) (not committed). |

The earlier **v1 sidecar-based toolkit is gone**: `immich_caption_and_tag.py`, `tag_stats.py`,
`taxonomy_manager.py`, `caption_noun_candidates.py`, `mirror_dc_subject_to_immich_xmp_tags.py`,
`remove_sidecar_tags_v2.py`, the Streamlit GUI, and their READMEs no longer exist, and the
v1-era working files (rescue scripts, tag-stats reports, the v1 cache DB) have been cleaned
out of the working directory.

## Installation

Target system: Ubuntu on an AMD Ryzen AI 9 HX 370 with a Radeon 890M iGPU (Vulkan via Mesa).
Nothing is AMD-specific except the VLM server setup — SigLIP runs on CPU, and any
OpenAI-compatible or Ollama VLM endpoint works for captions.

### 1. Python environment

Requires [uv](https://docs.astral.sh/uv/) and Python ≥ 3.14 (uv installs it automatically):

```bash
git clone <this-repo> immich-tagger
cd immich-tagger
uv sync
```

The SigLIP model (~3.5 GB) downloads from Hugging Face automatically on first run.

`ffmpeg` (any recent version, `apt install ffmpeg`) is an optional dependency used to extract
a still frame from video assets that have no Immich thumbnail; without it those assets are
skipped (`skipped_no_media`), never errored.

### 2. Immich credentials

Create `.env` in the project root (an Immich API key is created under
Account Settings → API Keys; it needs asset read/update and tag permissions):

```bash
IMMICH_URL=http://localhost:2283
IMMICH_API_KEY=<your-key>
```

The run scripts `source .env` and export both variables; the Python program reads them from the
environment (and falls back to reading `.env` itself).

### 3. VLM caption server (llama-server + Vulkan)

Captions use **Qwen3-VL 32B (Q4_K_M)** served by **llama.cpp's `llama-server`** (the binary Ollama
ships) with the Vulkan backend. Plain Ollama is not used for captioning.

```bash
curl -fsSL https://ollama.com/install.sh | sh      # provides llama-server and the ollama user
sudo mkdir -p /opt/models/qwen3vl32b && sudo chown $USER /opt/models/qwen3vl32b
cd /opt/models/qwen3vl32b
for f in Qwen3VL-32B-Instruct-Q4_K_M.gguf mmproj-Qwen3VL-32B-Instruct-F16.gguf; do
  curl -L -C - -O https://huggingface.co/Qwen/Qwen3-VL-32B-Instruct-GGUF/resolve/main/$f
done                                               # about 21 GB
sudo cp deploy/llama-vlm.service /etc/systemd/system/
sudo systemctl daemon-reload && sudo systemctl enable --now llama-vlm
curl http://localhost:8082/health                  # {"status":"ok"} once loaded (1-2 min)
```

Server flags that matter on this 27 GB shared-memory machine:

- `-np 1` and `-ngl 48` - one slot, partial GPU offload. Must match `--vlm-workers 1`.
- `-c 6144` and `--image-min-tokens 512` - larger values crashed the GPU (`ErrorDeviceLost`) in testing.
- `--cache-ram 0` - **keep this.** The default 8 GB prompt cache is useless for captioning and
  got the server OOM-killed during the backfill.

Throughput is about 110 photos an hour; a full ~18k recaption takes about 7 days.

## Running

### Incremental (the normal case)

```bash
./run_daily_new_images.sh
```

Processes assets created since the stored last-run date, then advances that bookmark. First ever
run (no bookmark) processes the whole library. Pass extra flags through, e.g.
`./run_daily_new_images.sh --dry-run --verbose`.

### Full reprocess

```bash
./run_reprocess_all.sh
```

Incremental pass first, then `--reprocess-all --reprocess-captions` over every asset. Assets
already processed under the current model signature are skipped, so this is resumable and cheap
to re-run; after a taxonomy or model change it re-does everything (see
[Updating and re-tagging](#updating-and-re-tagging)). Logs to `logs/reprocess_all.log`.

### Manual invocations

```bash
# Preview what would change, writing nothing
uv run python immich_caption_and_tag_v2.py \
  --labels-file labels_curated_hierarchical.txt \
  --taxonomy-map labels_taxonomy_map.csv \
  --db-path .immich_tagger_v2_cache.sqlite3 \
  --vlm-url http://localhost:8082 --vlm-api openai \
  --dry-run --verbose --limit 10

# Test the pipeline on one specific asset (repeatable flag)
uv run python immich_caption_and_tag_v2.py \
  --labels-file labels_curated_hierarchical.txt \
  --taxonomy-map labels_taxonomy_map.csv \
  --vlm-url http://localhost:8082 --vlm-api openai \
  --asset-id <IMMICH-ASSET-UUID> --force --verbose
```

To find an asset ID, search `POST /api/search/metadata` by `originalFileName` — the
UUID-looking segment in the on-disk storage path is a checksum shard, *not* the asset ID.

### Scheduling

The crontab lives on the host; a copy to restore from is in `deploy/crontab.example`.
Reboot survival also needs `cron`, `docker` and `llama-vlm` enabled at boot.

Both run scripts source `keep_immich_awake.sh`: the reverse proxy's idle gate stops Immich after
30 minutes without web visits and cannot see these jobs, so they wake it and keep pinging it.
On a machine without that gate, remove the `source` line.

Unattended upgrades can restart a transient `systemd-run` job; it resumes from the cache.

### Landmark geolocation (one-off, not part of the nightly run)

For photos with no GPS, `geolocate_landmarks.py` asks the caption model for world-famous landmarks
or places named by legible text, verifies the answer in a second pass, appends
`*Likely location: <place>.` to the caption and sets the asset's coordinates (looked up by place
name on OpenStreetMap Nominatim; no photo data is sent). Results are in `.geolocate_cache.sqlite3`.

```bash
./run_geolocate.sh                                  # resumable
uv run python geolocate_landmarks.py --sample --dry-run --limit 40   # preview
```

Recaptioning overwrites descriptions; `reapply_landmarks.py` (run at the end of
`run_reprocess_all.sh`) puts the notes back. The prompts were tuned with the earlier 8B model, so preview
with `--sample --dry-run` before running the pass again with a different model.

## Parameter reference

All flags of `immich_caption_and_tag_v2.py`, with defaults:

### Data sources

| Flag | Default | Meaning |
| --- | --- | --- |
| `--labels-file` | (required) | Newline-separated candidate labels; `#` lines are comments. |
| `--taxonomy-map` | none | CSV mapping label → hierarchical tag path(s). |
| `--db-path` | `.immich_tagger_v2_cache.sqlite3` | SQLite cache location. |

### Asset selection

| Flag | Default | Meaning |
| --- | --- | --- |
| *(none)* | — | Incremental: assets created after the stored last-run date. |
| `--reprocess-all` | off | Every asset in the library; also removes stale `ai:` tags before re-assigning. Respects the model-signature cache. |
| `--since ISO-DATE` | — | Assets created after this date (overrides the stored bookmark; doesn't update it). |
| `--asset-id UUID` | — | Only this asset (repeatable). For testing; doesn't update the bookmark. |
| `--reprocess-captions` | off | Regenerate captions even when a description already exists. |
| `--force` | off | Ignore the cache and re-classify anyway. |
| `--limit N` | 0 (no limit) | Stop after N assets. |
| `--stop-at HH:MM` | none | Stop gracefully at this local time (for overnight windows). |

### Models

| Flag | Default | Meaning |
| --- | --- | --- |
| `--device` | `auto` | `auto`/`cuda`/`cpu` for SigLIP (auto → CPU on this box; torch build has no ROCm). |
| `--zero-shot-model` | `google/siglip-so400m-patch14-384` | HF model for zero-shot tagging. |
| `--vlm-model` | `qwen3vl:32b` | Model name sent to the VLM server (llama-server ignores it — it serves one model — but Ollama uses it). |
| `--vlm-url` | `http://localhost:11434` | VLM server base URL. **The run scripts pass `http://localhost:8082`** (llama-server). |
| `--vlm-api` | `ollama` | `ollama` (`/api/chat`) or `openai` (`/v1/chat/completions`). **The run scripts pass `openai`.** |
| `--vlm-timeout` | 120 | Seconds to wait per caption. |
| `--vlm-workers` | 2 | Concurrent caption requests; match the server's parallel slots (`-np`). The run scripts pass 1. |
| `--caption-prompt` | built-in | Override the caption prompt template; `{people_clause}` is replaced with the names sentence. |
| `--skip-captioning` | off | Tags only, no VLM. |

### Classification thresholds

| Flag | Default | Meaning |
| --- | --- | --- |
| `--batch-size` | 8 | Images per SigLIP batch. |
| `--top-k` | 6 | Max labels kept per image (primary pass). |
| `--threshold` | 0.32 | Minimum sigmoid score (primary pass). |
| `--relative-threshold` | 0.70 | A label must also score ≥ 70% of the image's best label. |
| `--fallback-threshold` | 0.20 | Looser floor used only when the primary pass keeps nothing. |
| `--fallback-relative-threshold` | 0.50 | Relative floor for the fallback pass. |
| `--fallback-top-k` | 3 | Max labels from the fallback pass. |
| `--max-side` | 768 | Long-side pixel cap for images fed to SigLIP. |
| `--vlm-max-side` | 1024 | Long-side cap for images sent to the VLM (vision-model cost grows linearly with pixels; full 1440 px previews caption 3–4× slower). |

### Output

| Flag | Default | Meaning |
| --- | --- | --- |
| `--dry-run` | off | Print planned tags/captions; write nothing to Immich. |
| `--verbose` | off | Per-asset detail including top-5 raw scores. |
| `--no-caption-tags` | off | Disable the caption-noun fallback tagging. |

## Models, parameters, and prompts

### Tagging: SigLIP zero-shot

- Model: **`google/siglip-so400m-patch14-384`**, run on CPU via `transformers`.
- Each of the 330 candidate labels is embedded once at startup with the template
  **"This is a photo of {label}."**; per image, scores are
  `sigmoid(img_emb · txt_emb × logit_scale + logit_bias)` — identical output to the HF
  zero-shot pipeline, but ~4× faster because text embeddings aren't recomputed per batch.
- A label is kept if its score ≥ `0.32` **and** ≥ 70% of that image's best score, up to 6
  labels. If nothing survives, a fallback pass over the *same* scores applies looser floors
  (0.20 / 50%, up to 3 labels) so most images get at least something.

### Captioning: Qwen3-VL 32B via llama-server

- Served on `localhost:8082` by the `llama-vlm` systemd service (Vulkan, fully on the
  Radeon 890M iGPU).
- Request parameters: OpenAI chat-completions format, `temperature 0.3`, `max_tokens 160`,
  image resized to ≤ 1024 px long side and sent as base64 JPEG (quality 90).
- The default prompt (in `vlm_backend.py`):

  ```text
  Write one natural sentence describing this photo.
  {people_clause}
  {location_clause}
  If you see an animal or bird, identify the specific species (e.g. the exact bird or animal name, not just 'bird' or 'animal').
  Start the sentence directly — do not begin with 'The image shows', 'A photo of', 'This is', or 'In this image'.
  ```

  When Immich face recognition has named people in the photo, `{people_clause}` becomes:

  ```text
  The people in this photo are: <name1>, <name2>. Include their name(s) naturally in your
  sentence — do NOT output just a name alone.
  ```

  Otherwise the line is dropped. `{location_clause}` likewise adds the city, state and country
  from the photo's GPS data when Immich has them. Override the whole template with `--caption-prompt`.

### Pipeline concurrency

Three stages overlap so the iGPU stays busy: the main thread fetches thumbnails (4-way pooled)
and classifies batch N+1 on CPU while `--vlm-workers` caption threads keep llama-server's slots
fed with batch N, and a single writer thread does the Immich API writes and cache commits.
Bounded queues provide backpressure. Observed throughput during the 2026-07 backfill:
~165 s per 8-image batch (captioning is the bottleneck; SigLIP hides under it).

## The tag hierarchy: how it's created and used

Two files define it:

1. **`labels_curated_hierarchical.txt`** — the flat list of ~330 labels SigLIP can "see"
   (e.g. `person`, `birthday party`, `boat`). Organized in commented sections; only
   non-comment lines are used. This list is what the classifier scores — a concept absent
   here can never be tagged by the primary path.
2. **`labels_taxonomy_map.csv`** — `label,tags` rows mapping each label to one or more
   hierarchical paths, multiple paths separated by `|` (or `;`):

   ```csv
   label,tags
   boat,Water/Marine/Boat|Transportation/Boat
   birthday party,Events/Birthday
   ```

   A label with no mapping falls through as itself (normalized) — so unmapped labels still
   produce a flat tag rather than being dropped.

At write time every mapped path is normalized (lowercase, cleaned punctuation) and prefixed
with **`ai:`**, e.g. `ai:water/marine/boat`. `ImmichClient.ensure_tag()` then walks the path
and creates each missing ancestor as a real Immich tag with the correct `parentId`
(`ai:water` → `ai:water/marine` → `ai:water/marine/boat`), so the Immich UI shows a browsable
tree under the single `ai:` root. Tags are cached in memory per run, so existing tags cost
nothing.

The `ai:` prefix is the safety boundary: it's how the pipeline distinguishes its own tags from
human ones. Reprocess runs delete only `ai:*` tags before re-assigning; anything else is
untouchable.

**Caption-noun fallback:** if zero-shot produced no tags at all for an image but a caption
exists, the caption's words (crudely stemmed: `hiking → hike`, `dogs → dog`) are matched
against the taxonomy labels, and up to 5 matching labels' hierarchy tags are assigned. Disable
with `--no-caption-tags`.

### Where the two files come from (and how to regenerate them)

Neither file is produced by anything in this repo — both are **curated source data**,
checked in and edited by hand. Their history:

1. **Initial curation** (commit `0ef0514`, 2026-05-10): the label list and hierarchy map
   were authored manually — concepts chosen for being things SigLIP can plausibly score,
   grouped into commented sections, each given one or more hierarchy paths.
2. **One-time caption-mining extension** (commit `41e929b`, 2026-05-13): a since-removed
   v1 tool, `caption_noun_candidates.py`, read all existing captions (then in XMP
   sidecars), built a noun frequency table, filtered it (minimum total/per-document
   counts, a ceiling on "appears in too many captions to be discriminating", stopword and
   generic-noun lists), and appended ~50 surviving candidates to both files under a
   `Prospective/Nouns` section.

**To extend or edit them today**, change both files by hand, keeping them in sync:

- `labels_curated_hierarchical.txt`: one label per line; `# --- Section ---` comment lines
  are ignored, so use them freely for grouping. Labels should be short, visual, concrete
  phrases (`boat`, `birthday party`) — SigLIP scores them as-is.
- `labels_taxonomy_map.csv`: header `label,tags`; one row per label; multiple hierarchy
  paths separated by `|` (or `;`). A label without a row still works but produces a flat
  `ai:<label>` tag instead of a placed one.
- Verify a new label actually fires before trusting it: `--asset-id <uuid> --force
  --dry-run --verbose` shows the top-5 raw SigLIP scores (see "Updating and re-tagging").
- Both files feed the per-asset model signature, so any edit makes the next
  `--reprocess-all` run re-tag the whole library — that's the intended way changes roll out.

**To rebuild from scratch or mine fresh candidates**, use `generate_taxonomy.py`
(the v2 replacement for the removed sidecar tool — captions now come from Immich asset
descriptions via the API):

```bash
# 1. Mine noun candidates from every caption in the library (read-only, ~3 min
#    for ~19k assets). Writes tag_candidates.txt, ordered by frequency:
uv run python generate_taxonomy.py extract

# 2. Edit tag_candidates.txt by hand: DELETE the lines you don't want as labels.
#    The trailing "# 412x in 380 captions" comments are informational only.

# 3. Build the hierarchy from what's left. Each surviving label is assigned a
#    2-3 level path by the local llama-server (top-level categories default to
#    the ones in the existing taxonomy map; override with --top-levels).
#    Existing output files are backed up to *.bak-<timestamp> first:
uv run python generate_taxonomy.py build

# Preview the label -> path mapping without writing anything:
uv run python generate_taxonomy.py build --dry-run
```

Extraction filters people's names (from Immich face recognition — those belong to face
tags, not the taxonomy), caption boilerplate, and rare terms (`--min-count`, `--min-docs`,
`--max-doc-pct`). Adjacent-word phrases like `palm tree` are included by default
(`--no-bigrams` to disable). Expect to do real pruning in step 2 — the miner is
deliberately over-inclusive, and the hierarchy is only as good as the label list you
leave behind. After building, follow the re-tag workflow below: changing either file
invalidates every cache entry, so the next `--reprocess-all` re-tags the whole library.

## How captioning works

1. Only assets with **no existing description** are captioned (or all selected assets when
   `--reprocess-captions` is set) — human-written descriptions are never overwritten in
   normal runs.
2. The preview thumbnail is resized to ≤ 1024 px and sent to llama-server with the prompt
   above; named people from Immich face recognition are injected via `{people_clause}`.
3. A successful caption is written to the asset's description through
   `PUT /api/assets/{id}`. On VLM failure the existing description is kept and the asset is
   still tagged — captions are best-effort.
4. If the VLM server is unreachable at startup, the run continues tags-only with a warning.

## Updating and re-tagging

The cache stores a **model signature** per asset — a hash over the zero-shot model, VLM model,
the full label list, the full taxonomy map, and all thresholds. Change any of those and every
asset's cache entry no longer matches, so the next `--reprocess-all` run redoes everything;
unchanged configuration means `--reprocess-all` skips everything already done (that's also the
resume mechanism).

Typical workflows:

```bash
# 1. Edit the taxonomy (add a label, change a path) — then test on a handful of assets:
uv run python immich_caption_and_tag_v2.py \
  --labels-file labels_curated_hierarchical.txt --taxonomy-map labels_taxonomy_map.csv \
  --vlm-url http://localhost:8082 --vlm-api openai \
  --asset-id <uuid> --force --dry-run --verbose

# 2. Happy? Re-tag the whole library (tags only — keeps all existing captions, much faster):
nohup uv run python immich_caption_and_tag_v2.py \
  --labels-file labels_curated_hierarchical.txt --taxonomy-map labels_taxonomy_map.csv \
  --db-path .immich_tagger_v2_cache.sqlite3 \
  --reprocess-all --skip-captioning \
  >> logs/reprocess_all.log 2>&1 &

# 3. Or full re-tag + re-caption (days, not hours, for a ~19k-asset library):
nohup ./run_reprocess_all.sh &
```

Notes:

- `--reprocess-all` first strips the asset's existing `ai:` tags, then assigns the new set, so
  removed/renamed taxonomy paths disappear cleanly. Incremental runs never remove tags.
- Note that `--skip-captioning` is part of the model signature, so workflow 2 and workflow 3
  maintain separate cache generations — expected, just don't be surprised by the skip counts.
- Old parent tags that no longer have any children are *not* garbage-collected in Immich;
  prune those manually in the Immich UI if a rename leaves empty branches behind.
- New labels only take effect if SigLIP can plausibly score them — check with
  `demo_comparison.py` or `--asset-id ... --verbose` (shows the top-5 raw scores) before
  trusting a new label.
- Adding a label to `labels_curated_hierarchical.txt` without a row in
  `labels_taxonomy_map.csv` yields a flat `ai:<label>` tag; add the CSV row to place it in
  the hierarchy.

## Known limitation: failed captions are cached as done

If the VLM server is unreachable or times out mid-run, the asset keeps its old description but is
still recorded as processed. To requeue, delete the `asset_cache` rows (current `model_sig`) whose
description equals the previous one, then rerun. Export descriptions before changing models.

## Monitoring

- `tail -f logs/reprocess_all.log` / `logs/daily_new_images.log` — run output, per-run
  summary line: `Done. assets=... written=... skipped_cached=... skipped_no_media=...
  captions=... errors=...`. `skipped_no_media` counts assets with no thumbnail and no
  usable fallback (original download failed, or ffmpeg couldn't extract a video frame) —
  they are retried on the next reprocess run but don't fail the run. Per-asset error
  detail is only printed with `--verbose`.
- `logs/health.log` — hourly one-liners with temps, memory, PSI, `gpu_busy`, and
  `imgs_total` / `imgs_last_hour` straight from the cache DB. If `imgs_last_hour=0` while a
  run should be active, something is stuck.
- `sqlite3 .immich_tagger_v2_cache.sqlite3 "SELECT COUNT(*) FROM asset_cache"` — total
  processed assets.
- `journalctl -u llama-vlm -f` — VLM server logs; `curl localhost:8082/health` — liveness.
