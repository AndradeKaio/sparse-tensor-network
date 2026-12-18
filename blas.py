#!/usr/bin/env python3

import csv
import os
import subprocess
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "common"))
import mtx_tns  # noqa: E402

RUN = os.environ.get("RUN_PRISMA", os.path.join(HERE, "build", "einsum_run_prisma"))
EXPR = "ij,jk,kl->il"
FMT = "ds,dd,dd"
CONFIGS = ["fusion", "blas", "sparseauto"]
COLS = [
    "run",
    "config",
    "density",
    "threads",
    "N",
    "expression",
    "format",
    "compute",
    "status",
]


def gen(N, dens, outdir, seed=1):
    os.makedirs(outdir, exist_ok=True)
    rng = np.random.default_rng(seed)
    for k, (idx, ff) in enumerate(zip(EXPR.split("->")[0].split(","), FMT.split(","))):
        A = rng.standard_normal((N,) * len(idx))
        if "s" in ff:
            A *= rng.random((N,) * len(idx)) < dens
        mtx_tns.write(os.path.join(outdir, f"op{k}"), A, sparse=("s" in ff))


def run_cell(datadir, th, reps, config, N):
    if config == "sparseauto":
        import sweep
        _R, triples, status, _plan, _mem = sweep.run_sparseauto(
            datadir, EXPR, FMT, N, th, reps, timeout=1800
        )
        if status != "ok" or not triples:
            return None
        return [t[1] for t in triples]
    env = {
        **os.environ,
        "ESTIMATOR": "dc",
        "OMP_NUM_THREADS": str(th),
        "NO_RESULT": "1",
    }
    for k in ("FUSE", "NO_BLAS", "PRISMA_SERIAL"):
        env.pop(k, None)
    if config == "fusion":
        env["FUSE"] = "1"
        env["NO_BLAS"] = "1"
    else:  # blas
        env["OPENBLAS_NUM_THREADS"] = str(th)
    try:
        p = subprocess.run(
            [RUN, datadir, EXPR, "1", str(reps)],
            capture_output=True,
            text=True,
            env=env,
            timeout=1200,
        )
    except subprocess.TimeoutExpired:
        return None
    if p.returncode != 0:
        return None
    vals = []
    for ln in p.stdout.splitlines():
        try:
            vals.append(float(ln.strip()))
        except ValueError:
            pass
    return vals or None


def run_blas(a):
    sizes = [int(x) for x in str(a.sizes).split(",")]
    densities = [float(x) for x in str(a.dens).split(",")]
    threads = [int(x) for x in str(a.threads).split(",")]

    out = a.output
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    print(
        f"BLAS vs FUSION: {EXPR} [{FMT}]  sizes={sizes} dens={densities} "
        f"threads={threads}\n"
        f"  configs: {CONFIGS}  (per-rep rows; aggregate in plot.py; live = min of "
        f"{a.reps})\n",
        flush=True,
    )
    print(
        f"  {'N':6} {'dens':6} {'th':4} "
        + " ".join(f"{c:>12}" for c in CONFIGS)
        + "   best"
    )
    f = open(out, "w", newline="")
    w = csv.writer(f)
    w.writerow(COLS)
    try:
        for N in sizes:
            for d in densities:
                datadir = tempfile.mkdtemp(prefix=f"blas_N{N}_d{d}_")
                gen(N, d, datadir)
                for th in threads:
                    mins = {}
                    for cfg in CONFIGS:
                        vals = run_cell(datadir, th, a.reps, cfg, N)
                        if vals:
                            for i, c in enumerate(vals):  # store every rep, sweep style
                                w.writerow(
                                    [i, cfg, d, th, N, EXPR, FMT, f"{c:.6f}", "ok"]
                                )
                            mins[cfg] = min(vals)
                        else:
                            w.writerow([0, cfg, d, th, N, EXPR, FMT, "", "fail"])
                    f.flush()
                    cells = " ".join(
                        f"{mins[c]:12.3f}" if c in mins else f"{'--':>12}"
                        for c in CONFIGS
                    )
                    best = min(mins, key=mins.get) if mins else "--"
                    print(f"  {N:<6} {d:<6} {th:<4} {cells}   {best}", flush=True)
    finally:
        f.close()
    print(f"\n-> {out}", flush=True)
