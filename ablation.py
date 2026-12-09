#!/usr/bin/env python3
"""

Compare Prisma's different levels of optimization.
python3 ablation.py [--n 512] [--dens 0.1] [--threads 8] [--reps 8] [--repeat 3]
                  [--output ablation.csv]
"""

import argparse
import csv
import os
import subprocess
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RUN = os.path.join(HERE, "build", "einsum_run_prisma")

sys.path.insert(0, os.path.join(HERE, "common"))
import mtx_tns  # noqa: E402


# name, einsum, per-operand formats
CANDIDATES = [
    ("SDDMM-SpMM", "ij,ik,jk,jl->il", "ds,dd,dd,dd"),
    ("SpMM-SpMM", "ij,jk,kl->il", "ds,dd,dd"),
    ("SDDMM-SpMM-SpMM", "ij,ik,jk,jl,lm->im", "ds,dd,dd,dd,dd"),
    ("star", "ij,ik,il->jkl", "ds,ds,ds"),
]

CONFIGS = [
    ("no-fusion", {}),
    ("no-fusion-no-blas", {"NO_BLAS": "1"}),
    ("fusion", {"FUSE": "1"}),
    ("fusion-no-blas", {"FUSE": "1", "NO_BLAS": "1"}),
]


def gen(einsum, fmts, N, dens, outdir, seed=1):
    os.makedirs(outdir, exist_ok=True)
    rng = np.random.default_rng(seed)
    lhs = einsum.split("->")[0].split(",")
    for k, (idx, fmt) in enumerate(zip(lhs, fmts)):
        A = rng.standard_normal((N,) * len(idx))
        if "s" in fmt:
            A *= rng.random((N,) * len(idx)) < dens
        mtx_tns.write(os.path.join(outdir, f"op{k}"), A, sparse=("s" in fmt))


def run(einsum, outdir, env_extra, reps, threads, dump=False):
    env = {**os.environ, "OMP_NUM_THREADS": str(threads), "ESTIMATOR": "dc"}
    if not dump:
        env["NO_RESULT"] = "1"
    env.update(env_extra)
    try:
        p = subprocess.run(
            [RUN, outdir, einsum, "1", str(reps)],
            capture_output=True,
            text=True,
            env=env,
            timeout=600,
        )
    except subprocess.TimeoutExpired:
        return None
    if p.returncode != 0:
        return None
    times = []
    for ln in p.stdout.splitlines():
        parts = ln.split()
        try:
            times.append(float(parts[-1]))
        except (ValueError, IndexError):
            pass
    return min(times) if times else None


def best(einsum, outdir, env_extra, reps, threads, repeat):
    vals = [run(einsum, outdir, env_extra, reps, threads) for _ in range(repeat)]
    vals = [v for v in vals if v is not None]
    return min(vals) if vals else None


def sites(einsum, outdir):
    # Count how many expressions were actually fused
    env = {
        **os.environ,
        "FUSE": "1",
        "FUSE_DEBUG": "1",
        "DUMP_IR": "1",
        "ESTIMATOR": "dc",
        "OMP_NUM_THREADS": "1",
    }
    try:
        p = subprocess.run(
            [RUN, outdir, einsum, "1"],
            capture_output=True,
            text=True,
            env=env,
            timeout=120,
        )
    except subprocess.TimeoutExpired:
        return "?"
    return sum(1 for ln in p.stderr.splitlines() if "FUSING" in ln)


def check(einsum, outdir, threads):
    """Fused result vs unfused result over the output tensor (rtol 1e-6)."""
    run(einsum, outdir, {}, 1, threads, dump=True)
    ref = np.fromfile(os.path.join(outdir, "R_prisma.bin"), dtype=np.float64)
    run(einsum, outdir, {"FUSE": "1"}, 1, threads, dump=True)
    fus = np.fromfile(os.path.join(outdir, "R_prisma.bin"), dtype=np.float64)
    if ref.shape != fus.shape or ref.size == 0:
        return "shape?"
    d = np.abs(ref - fus)
    sc = np.abs(ref)
    nz = sc > 1e-12
    rel = (d[nz] / sc[nz]).max() if nz.any() else d.max()
    return "ok" if rel < 1e-6 else f"FAIL({rel:.1e})"


def _env1(key, default):
    # first comma-separated value, so list-valued env (DENS/THREADS) still works
    v = os.environ.get(key)
    return v.split(",")[0] if v else default


def main():
    ap = argparse.ArgumentParser()
    # defaults come from env so the params are reachable from `docker run -e ...`
    ap.add_argument("--n", type=int, default=int(_env1("N", "512")))
    ap.add_argument("--dens", type=float, default=float(_env1("DENS", "0.1")))
    ap.add_argument("--threads", type=int, default=int(_env1("THREADS", "8")))
    ap.add_argument("--reps", type=int, default=int(_env1("REPS", "8")))
    ap.add_argument("--repeat", type=int, default=int(_env1("REPEAT", "3")))
    ap.add_argument("--output", default=os.environ.get("OUTPUT", "ablation.csv"))
    run_ablation(ap.parse_args())


def run_ablation(a):
    labels = [c[0] for c in CONFIGS]
    print(
        f"Fusion ablation  N={a.n} d={a.dens} threads={a.threads} "
        f"(min of {a.reps} reps x {a.repeat} runs, ms)\n"
    )
    hdr = (
        f"{'kernel':18}"
        + "".join(f"{l:>20}" for l in labels)
        + f"{'sites':>7}{'fuse/nofuse':>13}{'check':>8}"
    )
    print(hdr)
    print("-" * len(hdr))

    with open(a.output, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "kernel",
                "einsum",
                "N",
                "dens",
                "threads",
                *labels,
                "sites",
                "fuse_speedup",
                "check",
            ]
        )
        for name, einsum, fmts in CANDIDATES:
            d = tempfile.mkdtemp(prefix=f"abl_{name}_")
            gen(einsum, fmts.split(","), a.n, a.dens, d)
            ns = sites(einsum, d)
            row = {
                lbl: best(einsum, d, env, a.reps, a.threads, a.repeat)
                for lbl, env in CONFIGS
            }
            chk = check(einsum, d, a.threads)
            sp = (
                row["no-fusion"] / row["fusion"]
                if row.get("no-fusion") and row.get("fusion")
                else float("nan")
            )
            cells = "".join(
                f"{(f'{row[l]:.3f}' if row[l] is not None else 'FAIL'):>20}"
                for l in labels
            )
            print(f"{name:18}{cells}{str(ns):>7}{sp:>12.2f}x{chk:>8}")
            w.writerow(
                [
                    name,
                    einsum,
                    a.n,
                    a.dens,
                    a.threads,
                    *[f"{row[l]:.4f}" if row[l] is not None else "" for l in labels],
                    ns,
                    f"{sp:.4f}" if sp == sp else "",
                    chk,
                ]
            )
    print(f"\n-> {a.output}")


if __name__ == "__main__":
    main()
