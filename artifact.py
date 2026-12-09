#!/usr/bin/env python3
"""prisma benchmark suite entry point.

Gathers all parameters and dispatches to one or more benchmarks via --benchmark
(default: all of them). Each benchmark's logic lives in its own module and is
exposed as a run_* function:
  sweep    -> sweep.run_sweep        (synthetic einsum sweep across contenders)
  mem      -> mem.run_mem            (SuiteSparse matrices; memory + estimators)
  ablation -> ablation.run_ablation  (fusion vs no-fusion vs no-blas)
"""

import time
import argparse
import os
import tempfile
import types

from ablation import run_ablation
from mem import run_mem
from sweep import run_sweep

HERE = os.path.dirname(os.path.abspath(__file__))


def total_time(elapsed):
    days, remainder = divmod(elapsed, 86400)
    hours, remainder = divmod(remainder, 3600)
    minutes, seconds = divmod(remainder, 60)
    print(f"Experiments ran for: {days}d {hours}h {minutes}m {seconds}s")


def main():
    ap = argparse.ArgumentParser(description="prisma benchmark suite")
    ap.add_argument(
        "--benchmark",
        default="sweep,mem,ablation",
        help="comma-separated benchmarks to run: sweep, mem, ablation",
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
    ap.add_argument("--reps", type=int, default=10)
    ap.add_argument("--modes", default="prisma,galley,taco,sparseauto")
    ap.add_argument("--check", default="true")
    ap.add_argument(
        "--estimator",
        default="dcstats",
        choices=["dcstats", "cohen"],
        help="nnz estimator the in-process planner uses (prisma modes)",
    )
    ap.add_argument(
        "--timeout",
        type=int,
        default=1800,
        help="per-cell wall-clock budget (s) for every contender",
    )
    # ablation parameter (n/dens are hardcoded 512/0.1 for now)
    ap.add_argument(
        "--repeat",
        type=int,
        default=3,
        help="ablation: process re-launches per cell (min taken, cuts cross-run noise)",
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
    # output files
    ap.add_argument(
        "--sweep-output",
        default=os.path.join(HERE, "sweep_results.csv"),
        help="output file with sweep results",
    )
    ap.add_argument(
        "--mem-output",
        default=os.path.join(HERE, "mem_results.csv"),
        help="output file with memory benchmark results",
    )
    ap.add_argument(
        "--ablation-output",
        default=os.path.join(HERE, "ablation_results.csv"),
        help="output file with ablation benchmark results",
    )
    a = ap.parse_args()
    benches = [b.strip() for b in a.benchmark.split(",") if b.strip()]
    start = time.perf_counter()
    if "sweep" in benches:
        run_sweep(
            types.SimpleNamespace(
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
                out=a.sweep_output,
                datadir=os.path.join(tempfile.gettempdir(), "prisma-bench-einsum"),
                save_plans=False,
            )
        )

    if "mem" in benches:
        run_mem(
            types.SimpleNamespace(
                matrices=a.suite_sparse_matrices,
                check=a.check,
                reps=a.reps,
                timeout=a.timeout,
                threads=a.threads,
                estimator="cohen,dc",
                no_galley=False,
                out=a.mem_output,
            )
        )

    if "ablation" in benches:
        run_ablation(
            types.SimpleNamespace(
                n=512,
                dens=0.1,
                threads=max(int(x) for x in a.threads.split(",")),
                reps=a.reps,
                repeat=a.repeat,
                output=a.ablation_output,
            )
        )
    total_time(f"Experiments ran for: {int(time.perf_counter() - start)}")


if __name__ == "__main__":
    main()
