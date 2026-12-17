#!/usr/bin/env python3
"""Hourly checkpoint of the tagger cache and the geolocation cache -> ~/backups/cache-checkpoints/ (keeps last 48 of each)."""
import glob
import os
import sqlite3
import time

base = "/home/jberman/Projects/immich-tagger"
d = os.path.expanduser("~/backups/cache-checkpoints")
os.makedirs(d, exist_ok=True)
stamp = time.strftime("%Y%m%dT%H%M")

for prefix, src, table in (
    ("cache", f"{base}/.immich_tagger_v2_cache.sqlite3", "asset_cache"),
    ("geo", f"{base}/.geolocate_cache.sqlite3", "geo"),
):
    if not os.path.exists(src):
        continue
    out = f"{d}/{prefix}-{stamp}.sqlite3"
    a = sqlite3.connect(src)
    b = sqlite3.connect(out)
    a.backup(b)
    b.close()
    rows = a.execute(f"select count(*) from {table}").fetchone()[0]
    print(time.strftime("%F %T"), "checkpoint", out, "rows", rows, flush=True)
    for f in sorted(glob.glob(f"{d}/{prefix}-*.sqlite3"))[:-48]:
        os.remove(f)
