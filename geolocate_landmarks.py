#!/usr/bin/env python3
"""Landmark geolocation pass for Immich photos that have no GPS data.

For each IMAGE asset without GPS coordinates, ask the local VLM (llama-vlm on :8082)
whether the photo shows a distinctive, identifiable building / monument / geographic
feature. A second skeptical pass must confirm it. Then append "*Likely location: <place>." to the
asset's Immich description (the asterisk marks it as inferred) and set the asset's coordinates.
Photos and captions stay on this machine; only the place name is sent to OpenStreetMap's
Nominatim service to look up coordinates.

Checkpointing: every asset's outcome is committed to its own SQLite DB
(.geolocate_cache.sqlite3) immediately, so a restart resumes where it left off.
`checkpoint_cache.py` also snapshots this DB hourly.

Usage:
    uv run python geolocate_landmarks.py [--dry-run] [--limit N] [--sample] [--workers 2]
"""
from __future__ import annotations

import argparse
import base64
import io
import json
import os
import queue
import re
import sqlite3
import sys
import threading
import time
import urllib.request

from PIL import Image

from immich_api import ImmichClient, load_dotenv
from immich_caption_and_tag_v2 import normalize_image_for_model

MARKER = "Likely location:"
MARK = "*" + MARKER  # asterisk = place was inferred by the model, not from GPS
_geo_lock = threading.Lock()
_last_geo = [0.0]


def geocode(place: str):
    """Place name -> (lat, lon) via OpenStreetMap Nominatim (sends only the place name). 1 req/s."""
    import urllib.parse
    for q in (place, ", ".join(place.split(",")[-2:])):
        with _geo_lock:
            time.sleep(max(0, 1.1 - (time.time() - _last_geo[0])))
            _last_geo[0] = time.time()
            try:
                req = urllib.request.Request(
                    "https://nominatim.openstreetmap.org/search?format=json&limit=1&q=" + urllib.parse.quote(q),
                    headers={"User-Agent": "personal-photo-tagger"})
                with urllib.request.urlopen(req, timeout=30) as r:
                    d = json.loads(r.read())
            except Exception:
                d = []
        if d:
            return float(d[0]["lat"]), float(d[0]["lon"])
        if "," not in place:
            break
    return None
DB_PATH = ".geolocate_cache.sqlite3"
PROMPT_VERSION = "v2"

PROMPT = """\
Identify the exact place shown in this photo ONLY if it is a world-famous or unmistakable landmark \
(e.g. Eiffel Tower, Golden Gate Bridge, Half Dome, a named glacier or mountain with a unique shape) \
or if legible text in the image (a sign, banner, storefront, plaque) explicitly names the place. \
Do NOT guess from general scenery: generic mountains, lakes, forests, beaches, coastlines, cityscapes, \
streets, houses, hotels, ships, interiors and typical tourist scenery are NOT identifiable. \
Similar-looking places are a common mistake, so if another location could plausibly look like this, answer false.

Reply with ONLY a JSON object, no other text:
{"identifiable": true or false, "place": "<landmark name>, <city or region>, <country>", \
"evidence": "<the specific visible feature or the exact sign text that proves it>", "confidence": "high" | "medium" | "low"}
Use "high" only if you would bet heavily on it. If unsure reply {"identifiable": false, "place": "", "evidence": "", "confidence": "low"}.\
"""

VERIFY_PROMPT = """\
A previous reviewer claims this photo was taken at: {place}. Their stated evidence: {evidence}.
Be a skeptical fact-checker. Is that evidence actually visible in the image, and does it uniquely pin down this exact place \
(not a look-alike elsewhere)? Reply with ONLY JSON: {{"verified": true or false, "reason": "<short>"}}\
"""


def ask_vlm(url: str, model: str, jpeg: bytes, prompt: str = None, timeout: int = 180) -> dict | None:
    b64 = base64.b64encode(jpeg).decode()
    body = {
        "model": model,
        "messages": [{"role": "user", "content": [
            {"type": "text", "text": prompt or PROMPT},
            {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}},
        ]}],
        "max_tokens": 120,
        "temperature": 0.0,
    }
    req = urllib.request.Request(f"{url}/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as r:
        text = json.loads(r.read())["choices"][0]["message"]["content"]
    m = re.search(r"\{.*\}", text, re.S)
    if not m:
        return None
    try:
        return json.loads(m.group(0))
    except json.JSONDecodeError:
        return None


def init_db(path: str) -> sqlite3.Connection:
    conn = sqlite3.connect(path, check_same_thread=False)
    conn.execute("""CREATE TABLE IF NOT EXISTS geo (
        asset_id TEXT PRIMARY KEY, prompt_version TEXT, status TEXT, place TEXT,
        confidence TEXT, ts REAL)""")
    conn.execute("CREATE TABLE IF NOT EXISTS geo_coords (asset_id TEXT PRIMARY KEY, lat REAL, lon REAL)")
    conn.commit()
    return conn


def clean_place(place: str) -> str:
    place = re.sub(r"\s+", " ", place).strip().strip(".")
    return place


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--vlm-url", default="http://localhost:8082")
    ap.add_argument("--vlm-model", default="qwen3vl:8b")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--limit", type=int, default=0, help="Stop after this many assets.")
    ap.add_argument("--sample", action="store_true", help="Use random assets instead of the full library (for review).")
    ap.add_argument("--dry-run", action="store_true", help="Print results; write nothing to Immich or the cache.")
    ap.add_argument("--db-path", default=DB_PATH)
    args = ap.parse_args()

    load_dotenv()
    client = ImmichClient(os.environ["IMMICH_URL"], os.environ["IMMICH_API_KEY"])
    conn = init_db(args.db_path)
    done = {r[0] for r in conn.execute("SELECT asset_id FROM geo WHERE status IN ('none','no_caption','nogeocode') OR prompt_version=?", (PROMPT_VERSION,))}

    if args.sample:
        source = (a for a in client.search_random(500))
    else:
        source = client.find_new_assets()

    def candidates():
        n = 0
        for a in source:
            if a.asset_type != "IMAGE" or a.has_gps or a.id in done:
                continue
            if args.sample:
                a = client.get_asset_by_id(a.id)
            yield a
            n += 1
            if args.limit and n >= args.limit:
                return

    q: queue.Queue = queue.Queue(maxsize=16)
    lock = threading.Lock()
    stats = {"seen": 0, "found": 0, "none": 0, "err": 0}

    def worker():
        while True:
            a = q.get()
            if a is None:
                return
            try:
                img = Image.open(io.BytesIO(client.get_thumbnail(a.id))).convert("RGB")
                vimg = normalize_image_for_model(img, 1024)
                buf = io.BytesIO()
                vimg.save(buf, "JPEG", quality=90)
                res = ask_vlm(args.vlm_url, args.vlm_model, buf.getvalue())
                place = clean_place(str((res or {}).get("place", "")))
                conf = str((res or {}).get("confidence", "")).lower()
                evidence = str((res or {}).get("evidence", "")).strip()
                ok = bool(res and res.get("identifiable") is True and conf == "high" and len(place) > 3 and len(evidence) > 8)
                if ok:  # independent skeptical second look
                    v = ask_vlm(args.vlm_url, args.vlm_model, buf.getvalue(),
                                VERIFY_PROMPT.format(place=place, evidence=evidence))
                    ok = bool(v and v.get("verified") is True)
                status = "found" if ok else "none"
                coords = geocode(place) if ok else None
                if ok and coords is None:
                    ok = False
                    status = "nogeocode"
                if ok and not args.dry_run:
                    cur = client.get_asset_by_id(a.id).description or ""
                    base = re.sub(rf"\s*\*?{re.escape(MARKER)}.*$", "", cur, flags=re.S).rstrip()
                    if base:  # never create a caption that is only a location
                        client.update_description(a.id, f"{base} {MARK} {place}.")
                        client._request("PUT", f"/api/assets/{a.id}",
                                        body={"latitude": coords[0], "longitude": coords[1]})
                    else:
                        status = "no_caption"
                with lock:
                    stats["seen"] += 1
                    stats["found" if status == "found" else "none"] += 1
                    if not args.dry_run:
                        conn.execute("INSERT OR REPLACE INTO geo VALUES (?,?,?,?,?,?)",
                                     (a.id, PROMPT_VERSION, status, place if ok else "", conf, time.time()))
                        if ok and coords:
                            conn.execute("INSERT OR REPLACE INTO geo_coords VALUES (?,?,?)", (a.id, coords[0], coords[1]))
                        conn.commit()
                    if ok or args.dry_run:
                        print(f"{a.id} {status} [{conf}] {place!r} {coords} ev={evidence[:80]!r} | {(a.description or '')[:110]}", flush=True)
                    if stats["seen"] % 100 == 0:
                        print(f"progress {stats}", flush=True)
            except Exception as exc:  # leave uncached so it is retried next run
                with lock:
                    stats["err"] += 1
                    print(f"error {a.id}: {exc}", file=sys.stderr, flush=True)

    threads = [threading.Thread(target=worker, daemon=True) for _ in range(args.workers)]
    for t in threads:
        t.start()
    for a in candidates():
        q.put(a)
    for _ in threads:
        q.put(None)
    for t in threads:
        t.join()
    print(f"Done {stats}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
