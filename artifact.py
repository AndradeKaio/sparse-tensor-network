#!/usr/bin/env python3
"""prisma benchmark suite entry point.

sweep    -> sweep.run_sweep        (synthetic einsum sweep across contenders)
mem      -> mem.run_mem            (SuiteSparse matrices: memory + estimators)
ablation -> ablation.run_ablation  (fusion vs no-fusion vs no-blas)
blas     -> blas.run_blas          (GEMM-like contractions: BLAS offload)

"""

import argparse
import os
import tempfile
import time
import types

from ablation import run_ablation
from blas import run_blas
from mem import run_mem
from sweep import run_sweep

HERE = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.environ.get("OUT_DIR", os.path.join(HERE, "results"))


def total_time(elapsed):
    days, remainder = divmod(int(elapsed), 86400)
    hours, remainder = divmod(remainder, 3600)
    minutes, seconds = divmod(remainder, 60)
    print(f"\nExperiments ran for: {days}d {hours}h {minutes}m {seconds}s", flush=True)


def banner(name, **params):
    line = "=" * 92
    kv = "  ".join(f"{k}={v}" for k, v in params.items() if v != "")
    print(f"\n{line}\n== Running [{name}]   {kv}\n{line}", flush=True)


def write_summary(path, args, runs, elapsed):
    """Record the run so a results directory is self-describing: the derived env,
    the top-level flags, and -- per benchmark -- the effective namespace it was
    actually called with (each benchmark takes a different set of flags)."""
    import datetime

    d, rem = divmod(int(elapsed), 86400)
    h, rem = divmod(rem, 3600)
    m, s = divmod(rem, 60)
    lines = [
        "# prisma benchmark suite run summary",
        f"timestamp  = {datetime.datetime.now().isoformat(timespec='seconds')}",
        f"benchmarks = {','.join(runs)}",
        f"elapsed    = {d}d {h}h {m}m {s}s",
        "",
        "# derived environment",
    ]
    lines += [
        f"{e:22} = {os.environ.get(e, '<unset>')}"
        for e in ("FUSE", "PRISMA_CONCORDANT")
    ]
    lines += ["", "# top-level flags (artifact.py; defaults included)"]
    lines += [f"{k:22} = {getattr(args, k)}" for k in sorted(vars(args))]
    for name, ns in runs.items():
        lines += ["", f"# [{name}] effective parameters"]
        lines += [f"{k:22} = {v}" for k, v in sorted(vars(ns).items())]
    with open(path, "w") as f:
        f.write("\n".join(lines) + "\n")
    print(f"wrote run summary -> {path}", flush=True)


def main():
    ap = argparse.ArgumentParser(description="prisma benchmark suite")
    ap.add_argument(
        "--benchmark",
        default="sweep,mem,ablation,blas",
        help="comma-separated benchmarks to run: sweep, mem, ablation, blas",
    )
    # shared parameters
    ap.add_argument("--sizes", default="128,256,512")
    ap.add_argument("--dens", default="0.1,0.01,0.001")
    ap.add_argument("--threads", default="1,8,16")
    ap.add_argument(
        "--galley-single-thread",
        default="true",
        help="galley runs single thread, skip multithread runs",
    )
    ap.add_argument("--reps", type=int, default=15)
    ap.add_argument("--modes", default="prisma,galley,taco,sparseauto")
    ap.add_argument("--check", default="true")
    ap.add_argument(
        "--estimator",
        default="dcstats",
        choices=["dcstats", "cohen"],
        help="nnz estimator the in-process planner uses (prisma modes)",
    )
    ap.add_argument(
        "--cohen-k",
        default="128,2048",
        help="mem benchmark: comma-separated Cohen KMV sketch sizes; each value "
        "reruns the cohen rows (precision/plan-time trade-off)",
    )
    ap.add_argument(
        "--timeout",
        type=int,
        default=1800,
        help="per-cell wall-clock budget (s) for every contender",
    )
    ap.add_argument(
        "--fuse",
        action="store_true",
        help="enables prisma fusion analysis and transformation",
    )
    ap.add_argument(
        "--concordant",
        default="false",
        help="true/false: run prisma's concordant transpose pass",
    )
    # input files
    ap.add_argument(
        "--expressions",
        default=os.path.join(HERE, "expressions.csv"),
        help="input file with all tensor expressions, format and dimensions",
    )
    ap.add_argument(
        "--suite-sparse-matrices",
        default=os.path.join(HERE, "suite_sparse.csv"),
        help="input file with the list of sparse matrices for the memory benchmark",
    )
    # output files (default under OUT_DIR so a mounted volume receives them)
    ap.add_argument(
        "--output",
        default=None,
        help="output file with `benchmark` results "
        "(default: results/<benchmark>_results.csv)",
    )
    ap.add_argument(
        "--summary",
        default=True,
        help="writes a summary of the benchmark suite",
        type=bool,
    )

    a = ap.parse_args()
    benches = [b.strip() for b in a.benchmark.split(",") if b.strip()]

    # A relative --output is resolved under OUT_DIR (the mounted volume), not the
    # container's working directory -- so `--output results.csv` and the default both
    # land in the mount. Only an absolute path escapes it.
    if a.output and not os.path.isabs(a.output):
        a.output = os.path.join(OUT_DIR, os.path.basename(a.output))

    # enables fusion across all benchmarks
    if a.fuse:
        os.environ["FUSE"] = "1"

    concordant_on = str(a.concordant).strip().lower() in ("true", "1", "yes", "on")
    if concordant_on:
        os.environ["PRISMA_CONCORDANT"] = "1"

    os.makedirs(OUT_DIR, exist_ok=True)
    dest = a.output or os.path.join(OUT_DIR, "<benchmark>_results.csv")
    print(
        f"prisma benchmark suite -> running {benches}  "
        f"(fusion {'on' if a.fuse else 'off'}, "
        f"concordant {'on' if concordant_on else 'off'}, results -> {dest})",
        flush=True,
    )
    start = time.perf_counter()

    def out_for(name):
        if a.output:
            if len(benches) <= 1:
                return a.output
            base, ext = os.path.splitext(a.output)
            return f"{base}_{name}{ext}"
        return os.path.join(OUT_DIR, f"{name}_results.csv")

    runs = {}  # benchmark name -> effective namespace it was called with (for the summary)

    if "sweep" in benches:
        banner(
            "sweep",
            modes=a.modes,
            sizes=a.sizes,
            dens=a.dens,
            threads=a.threads,
            reps=a.reps,
            estimator=a.estimator,
            check=a.check,
        )
        runs["sweep"] = types.SimpleNamespace(
            sizes=a.sizes,
            dens=a.dens,
            threads=a.threads,
            galley_single_thread=a.galley_single_thread,
            reps=a.reps,
            modes=a.modes,
            check=a.check,
            estimator=a.estimator,
            timeout=a.timeout,
            expr_file=a.expressions,
            out=out_for("sweep"),
            datadir=os.path.join(tempfile.gettempdir(), "prisma-bench-einsum"),
            save_plans=False,
        )
        run_sweep(runs["sweep"])

    if "mem" in benches:
        banner(
            "mem",
            matrices=os.path.basename(a.suite_sparse_matrices),
            threads=a.threads,
            reps=a.reps,
            check=a.check,
        )
        runs["mem"] = types.SimpleNamespace(
            matrices=a.suite_sparse_matrices,
            check=a.check,
            reps=a.reps,
            timeout=a.timeout,
            threads=a.threads,
            estimator="cohen,dc",
            cohen_k=a.cohen_k,
            modes="prisma,galley",
            no_galley=False,
            out=out_for("mem"),
        )
        run_mem(runs["mem"])

    if "ablation" in benches:
        # TODO: transform this environment into a runner parameter
        # let ablation controll fusion/no-fusion
        os.environ.pop("FUSE", None)
        banner(
            "ablation",
            n=512,
            dens=0.1,
            threads=max(int(x) for x in a.threads.split(",")),
            reps=a.reps,
        )
        runs["ablation"] = types.SimpleNamespace(
            n=512,
            dens=0.1,
            threads=max(int(x) for x in a.threads.split(",")),
            reps=a.reps,
            check=a.check,
            output=out_for("ablation"),
            modes=a.modes,
        )
        run_ablation(runs["ablation"])

    if "blas" in benches:
        bt = a.threads if a.threads != "1,8,16" else "16"
        bd = a.dens if a.dens != "0.1,0.01,0.001" else "0.001"
        bs = a.sizes if a.sizes != "128,256,512" else "512,1024,2048,4096,8192"
        banner("blas", sizes=bs, threads=bt, dens=bd, reps=a.reps)
        runs["blas"] = types.SimpleNamespace(
            sizes=bs, threads=bt, dens=bd, reps=a.reps, output=out_for("blas")
        )
        run_blas(runs["blas"])

    elapsed = time.perf_counter() - start
    total_time(elapsed)

    if a.summary is True:
        write_summary(os.path.join(OUT_DIR, "summary.txt"), a, runs, elapsed)


if __name__ == "__main__":
    main()
