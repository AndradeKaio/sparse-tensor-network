#!/usr/bin/env python3
"""Pre-download the SuiteSparse matrices listed in suite_sparse.csv into
$SUITESPARSE_CACHE, so `mem` runs don't re-fetch them every time.
"""

import csv
import os
import sys

import ssgetpy

csv_path = sys.argv[1] if len(sys.argv) > 1 else "suite_sparse.csv"
cache = os.environ.get("SUITESPARSE_CACHE", "/opt/suitesparse")
os.makedirs(cache, exist_ok=True)

rows = []
with open(csv_path) as f:
    for line in f:
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        parts = next(csv.reader([line]))
        if parts[0].strip().lower() == "id":
            continue
        rows.append((int(parts[0]), parts[1].strip()))

ok = miss = 0
for mid, name in rows:
    mtx = os.path.join(cache, name, f"{name}.mtx")
    if os.path.exists(mtx):
        ok += 1
        print(f"[prefetch] cached   {name}", flush=True)
        continue
    try:
        hits = ssgetpy.search(mid)
        if not hits:
            miss += 1
            print(f"[prefetch] MISSING  id={mid} {name}", flush=True)
            continue
        hits[0].download(format="MM", destpath=cache, extract=True)
        ok += 1
        print(f"[prefetch] fetched  {name}", flush=True)
    except Exception as e:
        miss += 1
        print(f"[prefetch] FAILED   {name} ({type(e).__name__}: {e})", flush=True)

print(
    f"[prefetch] done: {ok}/{len(rows)} available ({miss} missing) -> {cache}",
    flush=True,
)
