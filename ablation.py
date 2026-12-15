#!/usr/bin/env python3
"""

Compare Prisma's different levels of optimization.
python3 ablation.py [--n 512] [--dens 0.1] [--threads 8] [--reps 8]
                  [--output results/ablation_results.csv]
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

sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "common"))
import mtx_tns  # noqa: E402
import sweep  # noqa: E402  (reuse the SparseAuto runner)


BASELINE_TIMEOUT = int(os.environ.get("BASELINE_TIMEOUT", "300"))


def run_sparseauto(einsum, outdir, fmt, N, reps, threads=16):
    """Run SparseAuto live (its optimizer-chosen schedule, compiled + timed) as the
    ablation baseline; one row per rep is stored (sweep style)."""
    _R, triples, status, plan_ms, _mem = sweep.run_sparseauto(
        outdir, einsum, fmt, N, threads, reps, timeout=BASELINE_TIMEOUT
    )
    if status != "ok" or not triples:
        return {
            "status": status if status == "ok" else status or "nosparseauto",
            "threads": threads,
        }
    return {"status": "ok", "threads": threads, "plan_ms": plan_ms, "triples": triples}


# name, einsum, per-operand formats
CANDIDATES = [
    ("SDDMM-SpMM", "ij,ik,jk,jl->il", "ds,dd,dd,dd"),
    ("SpMM-SpMM", "ij,jk,kl->il", "ds,dd,dd"),
    ("SDDMM-SpMM-SpMM", "ij,ik,jk,jl,lm->im", "ds,dd,dd,dd,dd"),
    ("SpMM-GEMM", "ij,ik,kl->jl", "ds,dd,dd"),
    ("SpMM-GEMM-GEMM", "ij,ik,kl,lm->jm", "ds,dd,dd,dd"),
    ("chain3", "ij,jk,kl->il", "ds,ds,ds"),
    ("chain4", "ij,jk,kl,lm->im", "ds,ds,ds,ds"),
    ("chain5", "il,ij,jk,kl->il", "ss,dd,dd,dd"),
    ("SDDMM-SpMM-had", "ik,kj,kj,jl->il", "ds,dd,dd,dd"),
    ("TTMc-3D", "ikl,lj,kj,jm->im", "dss,dd,dd,dd"),
]

CONFIGS = [
    (),  # model: cost-model tree, serial, no fusion/blas
    ("parallel",),  # + parallelization
    ("blas", "parallel"),  # + library offload only (no fusion)
    ("fusion", "parallel"),  # + fusion only
    ("fusion", "blas", "parallel"),  # + fusion and offload
]


def opt_label(passes):
    return ",".join(passes) if passes else "model"


def env_for(passes, threads):
    env = {"ESTIMATOR": "dc"}
    if "parallel" in passes:
        th = threads
    else:
        env["PRISMA_SERIAL"] = "1"
        th = 1
    if "fusion" in passes:
        env["FUSE"] = "1"
    if "blas" not in passes:
        env["NO_BLAS"] = "1"
    return env, th


def gen(einsum, fmts, N, dens, outdir, seed=1):
    os.makedirs(outdir, exist_ok=True)
    rng = np.random.default_rng(seed)
    lhs = einsum.split("->")[0].split(",")
    dense = []
    for k, (idx, fmt) in enumerate(zip(lhs, fmts)):
        A = rng.standard_normal((N,) * len(idx))
        if "s" in fmt:
            A *= rng.random((N,) * len(idx)) < dens
        dense.append(A)
        mtx_tns.write(os.path.join(outdir, f"op{k}"), A, sparse=("s" in fmt))
    return dense


def _relerr(R, ref):
    if R is None:
        return "norun"
    R = np.asarray(R, float).ravel()
    if R.shape != ref.shape:
        return f"shape{tuple(R.shape)}!={tuple(ref.shape)}"
    m = np.abs(ref) > 1e-9
    e = (
        (np.abs(R - ref)[m] / np.abs(ref)[m]).max()
        if m.any()
        else float(np.abs(R - ref).max())
    )
    return "ok" if e < 1e-3 else f"MISMATCH({e:.1e})"


def verify(einsum, fmt, d, oracle, N, threads):
    """Verify at the FULL benchmark N on the same inputs as the timed runs:
    OR = oracle(np.einsum); R = prisma output, R2 = SparseAuto output.
    R matches OR -> prisma ok; R2 matches OR -> sparseauto ok."""
    pr = sweep.run_prisma_one(d, einsum, N, threads, 1, {"ESTIMATOR": "dc"})
    sa = sweep.run_sparseauto(d, einsum, fmt, N, threads, 1, timeout=BASELINE_TIMEOUT)
    return {
        "prisma": _relerr(pr[0], oracle),
        "sparseauto": _relerr(sa[0], oracle) if sa[2] == "ok" else sa[2],
    }


def _f(x):
    try:
        return float(x)
    except ValueError:
        return None


def _avg_triple(triples):  # mean of (symbolic, compute, total) over the reps
    n = len(triples)
    return tuple(sum(t[i] for t in triples) / n for i in range(3))


def run_once(einsum, outdir, passes, reps, threads):
    extra, th = env_for(passes, threads)
    env = {**os.environ, "OMP_NUM_THREADS": str(th), "NO_RESULT": "1"}
    for k in ("FUSE", "NO_BLAS", "PRISMA_SERIAL"):
        env.pop(k, None)  # each config's flags come only from env_for, not ambient
    env.update(extra)
    try:
        p = subprocess.run(
            [RUN, outdir, einsum, "1", str(reps)],
            capture_output=True,
            text=True,
            env=env,
            timeout=600,
        )
    except subprocess.TimeoutExpired:
        return {"status": "timeout", "threads": th}
    if p.returncode != 0:
        return {"status": f"rc{p.returncode}", "threads": th}
    triples = []
    for ln in p.stdout.splitlines():
        nums = [v for v in (_f(x) for x in ln.split()) if v is not None]
        if len(nums) >= 3:
            triples.append((nums[0], nums[1], nums[2]))
        elif len(nums) == 1:
            triples.append((0.0, nums[0], nums[0]))
    plan_ms = ""
    for ln in p.stderr.splitlines():
        if "plan_ms=" in ln:
            plan_ms = ln.split("plan_ms=", 1)[1].strip()
    if not triples:
        return {"status": "notime", "threads": th}
    return {"status": "ok", "threads": th, "plan_ms": plan_ms, "triples": triples}


def _env1(key, default):
    v = os.environ.get(key)
    return v.split(",")[0] if v else default


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=int(_env1("N", "512")))
    ap.add_argument("--dens", type=float, default=float(_env1("DENS", "0.1")))
    ap.add_argument("--threads", type=int, default=int(_env1("THREADS", "8")))
    ap.add_argument("--reps", type=int, default=int(_env1("REPS", "8")))
    ap.add_argument(
        "--check",
        default=_env1("CHECK", "true"),
        help="verify prisma & SparseAuto outputs match the numpy oracle (full N) before timing",
    )
    ap.add_argument(
        "--modes",
        default="prisma",
        help="ignored; ablation runs the prisma stages + a live SparseAuto baseline",
    )
    ap.add_argument(
        "--output",
        default=os.environ.get(
            "OUTPUT", os.path.join(HERE, "results", "ablation_results.csv")
        ),
    )
    run_ablation(ap.parse_args())


COLS = [
    "run",
    "compiler",
    "opt",
    "name",
    "expression",
    "format",
    "threads",
    "density",
    "plan_ms",
    "symbolic",
    "compute",
    "total",
    "status",
]


def _fmt(v):
    return f"{v:.6f}" if isinstance(v, (int, float)) else ""


def run_ablation(a):
    print(
        f"Ablation  N={a.n} d={a.dens} threads={a.threads} "
        f"(avg of {a.reps} reps, ms)\n",
        flush=True,
    )
    output_file = a.output
    os.makedirs(os.path.dirname(os.path.abspath(output_file)), exist_ok=True)
    with open(output_file, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(COLS)
        for name, einsum, fmts in CANDIDATES:
            d = tempfile.mkdtemp(prefix=f"abl_{name}_")
            dense = gen(einsum, fmts.split(","), a.n, a.dens, d)
            print(f"{name}  ({einsum})", flush=True)
            if str(getattr(a, "check", "true")).lower() in ("1", "true", "yes"):
                oracle = np.asarray(
                    np.einsum(einsum, *dense, optimize=True), float
                ).ravel()
                v = verify(einsum, fmts, d, oracle, a.n, a.threads)
                print(
                    f"  check(N={a.n})  prisma={v['prisma']}  sparseauto={v['sparseauto']}",
                    flush=True,
                )

            def emit(compiler, opt, r):
                # store every rep (sweep style): one row per timing repetition
                triples = r.get("triples")
                if r["status"] == "ok" and triples:
                    for i, (sym, comp, tot) in enumerate(triples):
                        w.writerow(
                            [
                                i,
                                compiler,
                                opt,
                                name,
                                einsum,
                                fmts,
                                r["threads"],
                                a.dens,
                                r.get("plan_ms", ""),
                                _fmt(sym),
                                _fmt(comp),
                                _fmt(tot),
                                "ok",
                            ]
                        )
                    mean = sum(t[2] for t in triples) / len(triples)
                else:
                    w.writerow(
                        [
                            0,
                            compiler,
                            opt,
                            name,
                            einsum,
                            fmts,
                            r.get("threads", ""),
                            a.dens,
                            r.get("plan_ms", ""),
                            "",
                            "",
                            "",
                            r["status"],
                        ]
                    )
                    mean = None
                f.flush()
                th = r.get("threads", "")
                result = (
                    f"{mean:>10.4f} ms ({len(triples)} reps)"
                    if mean is not None
                    else r["status"]
                )
                # per-run log, flushed so it streams live (sweep style)
                print(f"  {compiler:11}{opt:22}th={th!s:<3}{result}", flush=True)

            emit(
                "sparseauto",
                "baseline",
                run_sparseauto(einsum, d, fmts, a.n, a.reps, 1),
            )
            emit(
                "sparseauto",
                "baseline",
                run_sparseauto(einsum, d, fmts, a.n, a.reps, a.threads),
            )
            for passes in CONFIGS:
                emit(
                    "prisma",
                    opt_label(passes),
                    run_once(einsum, d, passes, a.reps, a.threads),
                )
    print(f"\n-> {output_file}", flush=True)


if __name__ == "__main__":
    main()
