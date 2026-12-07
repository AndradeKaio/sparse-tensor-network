#!/usr/bin/env python3
"""
python3 artifact.py --einsum   # synthetic einsum sweep (prisma vs galley/taco/sparseauto)
python3 artifact.py --real     # real SuiteSparse matrices (Cohen estimator showcase)
"""

import argparse
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))

EINSUM = [
    sys.executable,
    os.path.join(HERE, "bench_modes.py"),
    "--modes",
    "prisma,galley,taco,sparseauto",
    "--sizes",
    "128,256,512",
    "--dens",
    "0.1,0.01,0.001",
    "--threads",
    "1,8,16",
    "--reps",
    "10",
]

REAL = [
    sys.executable,
    os.path.join(HERE, "real", "bench_real.py"),
    "--matrices",
    os.path.join(HERE, "real", "suite_sparse.csv"),
    "--expression",
    "ij,kj,kl->il",
    "--reps",
    "10",
]


def main():
    ap = argparse.ArgumentParser(description="prisma benchmark suite")
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument(
        "--einsum", action="store_true", help="synthetic einsum sweep across contenders"
    )
    g.add_argument(
        "--real",
        action="store_true",
        help="real SuiteSparse matrices: Cohen estimator vs dcstats/galley",
    )
    a = ap.parse_args()
    cmd = list(EINSUM if a.einsum else REAL)
    out_dir = os.environ.get("OUT_DIR")
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
        cmd += ["--out", os.path.join(out_dir, "results.csv" if a.einsum else "real_result.csv")]
    sys.exit(subprocess.run(cmd).returncode)


if __name__ == "__main__":
    main()
