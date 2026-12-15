"""
Run Prisma under Cohen estimator on real sparse matrices from the Suite Sparse Collection.
Compares only against galley which is the most complete contraction engine.
Measures:
- precision (nonzero count)
- plans (do they match?)
- execution-time
- mem-consumption
- planning time
Cohen can be much more precise but slower than dcstats.
"""

import argparse
import csv
import os
import re
import subprocess
import sys
import warnings
from datetime import datetime

import numpy as np
import scipy.io as sio
import scipy.sparse as sp
import ssgetpy

warnings.filterwarnings("ignore", message=".*spmatrix.*", category=DeprecationWarning)

HERE = os.path.dirname(os.path.abspath(__file__))
RUN_PRISMA = os.environ.get(
    "RUN_PRISMA", os.path.join(HERE, "build", "einsum_run_prisma")
)
GALLEY = os.environ.get("RUN_GALLEY", os.path.join(HERE, "runners", "galley_bench.jl"))
JULIA = os.environ.get("JULIA", "julia")
MEMWRAP = os.path.join(HERE, "common", "memwrap.py")

CACHE = os.environ.get(
    "SUITESPARSE_CACHE", "/tmp/suitesparse"
)  # SuiteSparse .mtx cache (baked at /opt/suitesparse in the image)
DATADIR = "/tmp/prisma-real"  # per-matrix operand scratch

EXPRESSION = "ij,kj,kl->il"


def load_matrices(matrices_file):
    """Parse the CSV `id,name,M,N,density` (header + # comments allowed)."""
    rows = []
    with open(matrices_file) as f:
        for line in f:
            s = line.strip()
            if not s or s.startswith("#"):
                continue
            parts = next(csv.reader([line]))
            if parts[0].strip().lower() == "id":
                continue
            rows.append({"id": int(parts[0]), "name": parts[1].strip()})
    return rows


def fetch_matrix(mid, name):
    """Download+extract the matrix by SuiteSparse id via ssgetpy (cached)."""
    mtx = os.path.join(CACHE, name, f"{name}.mtx")
    if not os.path.exists(mtx):
        hits = ssgetpy.search(mid)
        if not hits:
            raise FileNotFoundError(f"SuiteSparse id {mid} ({name}) not found")
        hits[0].download(format="MM", destpath=CACHE, extract=True)
    return mtx


def write_operands(A, nops, datadir):
    """Write the same matrix A into op0..op{nops-1}.mtx (coordinate, 1-indexed)."""
    os.makedirs(datadir, exist_ok=True)
    coo = A.tocoo()
    for k in range(nops):
        sio.mmwrite(os.path.join(datadir, f"op{k}.mtx"), coo, field="real")


def oracle(A):
    """Actual nnz of A.A^T.A and its two candidate intermediates (scipy).
    Keyed by the sorted output-index signature the plan nodes report."""
    AAt = A @ A.T
    AAt.eliminate_zeros()
    AtA = A.T @ A
    AtA.eliminate_zeros()
    # A (A^T A) == A A^T A, built from the smaller Gram
    out = A @ AtA
    out.eliminate_zeros()
    return {"ik": AAt.nnz, "jl": AtA.nnz, "il": out.nnz}


def run_prisma(datadir, expression, est, nthreads, timeout, reps, cohen_k=None):
    """Unified prisma runner (ESTIMATOR=est): plan + execute + time. Parses
    est_out_nnz/summary/plan_ms (stderr) + per-rep exec times (stdout).
    cohen_k sets the Cohen KMV sketch size (COHEN_K); ignored by other estimators."""
    env = {
        **os.environ,
        "ESTIMATOR": est,
        "OMP_NUM_THREADS": str(nthreads),
        "NO_RESULT": "1",  # skip the N^2 verification densify: measure compute footprint
    }
    if cohen_k is not None:
        env["COHEN_K"] = str(cohen_k)
    try:
        pr = subprocess.run(
            [sys.executable, MEMWRAP, RUN_PRISMA, datadir, expression, "1", str(reps)],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            timeout=timeout,
            env=env,
        )
    except subprocess.TimeoutExpired:
        return {"status": "timeout"}
    if pr.returncode != 0:
        return {"status": f"rc{pr.returncode}"}
    r = {"status": "ok"}
    totals = []
    for ln in pr.stdout.splitlines():
        nums = []
        for x in ln.split():
            try:
                nums.append(float(x))
            except ValueError:
                pass
        if len(nums) >= 3:
            totals.append(nums[2])
        elif len(nums) == 1:
            totals.append(nums[0])
    if totals:
        r["exec_ms"] = min(totals)
    for ln in pr.stderr.splitlines():
        m = re.search(r"\[rp\] est_out_nnz=([\d.]+)", ln)
        if m:
            r["est_out"] = float(m.group(1))
        m = re.search(r"\[rp\] summary:\s*(\S+)", ln)
        if m:
            r["summary"] = m.group(1)
        m = re.search(r"plan_ms=([\d.]+)", ln)
        if m:
            r["plan_ms"] = m.group(1)
        if ln.startswith("__MEM_KB__"):
            r["mem_mb"] = int(ln.split()[1]) / 1024
    return r


def run_galley(datadir, expression, N, nthreads, timeout, reps=10):
    """Run the shared galley runner; parse the unified markers it also emits for
    the einsum sweep: GALLEY_MS (exec, one per rep), PLAN_MS (opt time), NNZ_OUT
    (actual output nnz), + galley_plan.txt (chosen plan, for the plan-match)."""
    env = {**os.environ, "SAVE_PLANS": "1", "OMP_NUM_THREADS": str(nthreads)}
    try:
        pr = subprocess.run(
            [
                sys.executable,
                MEMWRAP,
                JULIA,
                f"--threads={nthreads}",
                GALLEY,
                datadir,
                expression,
                str(N),
                str(reps),
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            timeout=timeout,
            env=env,
        )
    except (subprocess.TimeoutExpired, FileNotFoundError):
        return {"status": "nogalley"}
    ex = [float(x) for x in re.findall(r"GALLEY_MS\s+([\d.eE+-]+)", pr.stdout or "")]
    m = re.search(r"PLAN_MS\s+([\d.eE+-]+)", pr.stderr or "")
    mn = re.search(r"NNZ_OUT\s+(\d+)", pr.stdout or "")
    mm = re.search(r"__MEM_KB__\s+(\d+)", pr.stderr or "")
    pf = os.path.join(datadir, "galley_plan.txt")
    plan = open(pf).read() if os.path.exists(pf) else ""
    return {
        "status": "ok" if pr.returncode == 0 else f"rc{pr.returncode}",
        "plan_ms": m.group(1) if m else "",
        "exec_ms": min(ex) if ex else None,
        "nnz_out": int(mn.group(1)) if mn else None,
        "mem_mb": int(mm.group(1)) / 1024 if mm else None,
        "plan": plan,
    }


def qerror(est, act):
    if not est or not act or min(est, act) <= 0:
        return float("nan")
    return max(est / act, act / est)


# ------------------------------------------------------------------- table ----
COLS = [
    ("matrix", 22, "<"),
    ("runner", 8, "<"),
    ("estimator", 9, "<"),
    ("plan", 20, "<"),
    ("est_out", 11, ">"),
    ("act_out", 11, ">"),
    ("q_out", 7, ">"),
    ("plan_ms", 9, ">"),
    ("exec_ms", 10, ">"),
    ("mem_MB", 8, ">"),
    ("status", 9, "<"),
]


def _row(vals):
    return "  ".join(f"{str(v):{a}{w}}" for v, (_, w, a) in zip(vals, COLS))


def run(
    expression,
    matrix,
    modes,
    result_file,
    estimators=("cohen", "dc"),
    cohen_ks=(128, 2048),
    nthreads=8,
    check=True,
    do_prisma=True,
    do_galley=True,
    timeout=1800,
    reps=10,
):
    """Run the enabled contenders on one matrix; append metrics to result_file."""
    mid, name = matrix["id"], matrix["name"]
    label = name
    nops = len(expression.split("->")[0].split(","))
    try:
        A = sp.csr_matrix(sio.mmread(fetch_matrix(mid, name)), dtype=np.float64)
        A.eliminate_zeros()
    except Exception:
        print(_row([label, "-", "-", "-", "-", "-", "-", "-", "fetchfail"]), flush=True)
        return
    write_operands(A, nops, DATADIR)
    act = oracle(A) if check else {}
    out_act = act.get("il", "")

    output_file = result_file
    with open(output_file, "a", newline="") as f:
        w = csv.writer(f)
        runs = []
        if "prisma" in modes:
            for est in estimators:
                if est == "cohen":
                    # rerun the cell once per Cohen sketch size; tag the row cohen@<k>
                    for k in cohen_ks:
                        r = run_prisma(
                            DATADIR, expression, est, nthreads, timeout, reps,
                            cohen_k=k,
                        )
                        r["estimator"] = f"cohen@{k}"
                        runs.append(("prisma", r))
                else:
                    r = run_prisma(
                        DATADIR, expression, est, nthreads, timeout, reps
                    )
                    r["estimator"] = est
                    runs.append(("prisma", r))
        if "galley" in modes:
            g = run_galley(
                DATADIR, expression, max(A.shape), nthreads, timeout, reps
            )
            g["estimator"] = ""
            runs.append(("galley", g))

        for runner, r in runs:
            st = r.get("status", "?")
            est_tag = r.get("estimator", "")
            summ = "galley" if runner == "galley" else r.get("summary", "-")
            est_out = r.get("est_out", "")
            q = qerror(est_out, out_act) if runner != "galley" else float("nan")
            pms = r.get("plan_ms", "")
            exec_ms = r.get("exec_ms")
            mem = r.get("mem_mb")
            if st == "ok":
                print(
                    _row(
                        [
                            label,
                            runner,
                            est_tag,
                            summ,
                            f"{est_out:.0f}" if est_out else "-",
                            out_act,
                            f"{q:.2f}" if q == q else "-",
                            f"{float(pms):.3f}" if pms else "-",
                            f"{exec_ms:.3f}" if exec_ms else "-",
                            f"{mem:.0f}" if mem else "-",
                            st,
                        ]
                    ),
                    flush=True,
                )
            else:
                print(
                    _row(
                        [
                            label,
                            runner,
                            est_tag,
                            "-",
                            "-",
                            out_act,
                            "-",
                            "-",
                            "-",
                            "-",
                            st,
                        ]
                    ),
                    flush=True,
                )
            density = A.nnz / (A.shape[0] * A.shape[1])
            w.writerow(
                [
                    0,
                    runner,
                    name,
                    est_tag,
                    expression,
                    nthreads,
                    f"{density:.3e}",
                    A.shape[0],
                    A.nnz,
                    summ,
                    pms,
                    f"{exec_ms:.4f}" if exec_ms else "",
                    st,
                    f"{mem:.1f}" if mem else "",
                    est_out,
                    out_act,
                    f"{q:.4f}" if q == q else "",
                    r.get("nnz_out", ""),
                ]
            )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--matrices", default=os.path.join(HERE, "suite_sparse.csv"))
    ap.add_argument("--check", default="true")
    ap.add_argument("--reps", type=int, default=10)
    ap.add_argument("--timeout", type=int, default=1800)
    ap.add_argument("--threads", default="1,8,16")
    ap.add_argument(
        "--estimator",
        default="cohen,dc",
        help="comma-separated nnz estimators run as prisma rows (cohen, dc)",
    )
    ap.add_argument(
        "--cohen-k",
        default="128,2048",
        help="comma-separated Cohen KMV sketch sizes; each reruns the cohen rows",
    )
    ap.add_argument("--modes", default="prisma,galley")
    ap.add_argument("--no-galley", action="store_true")
    ap.add_argument("--out", default="real_result.csv")
    run_mem(ap.parse_args())


def run_mem(a):
    check = str(a.check).lower() in ("1", "true", "yes")
    ths = [int(x) for x in a.threads.split(",")]
    nthreads = next((t for t in ths if t > 1), 8)
    estimators = [e.strip() for e in a.estimator.split(",") if e.strip()]
    cohen_ks = [int(x) for x in str(getattr(a, "cohen_k", "128,2048")).split(",") if x.strip()]
    modes = a.modes.split(",")

    os.makedirs(CACHE, exist_ok=True)
    os.makedirs(DATADIR, exist_ok=True)
    with open(a.out, "w", newline="") as f:
        f.write(
            f"# {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}  expr={EXPRESSION}"
            f"  estimator={a.estimator}  threads={nthreads}\n"
        )
        csv.writer(f).writerow(
            [
                "run",
                "compiler",
                "name",
                "estimator",
                "expression",
                "threads",
                "density",
                "dimensions",
                "nnz",
                "summary",
                "plan_ms",
                "total",
                "status",
                "peak_rss_mb",
                "est_out_nnz",
                "actual_out_nnz",
                "q_out",
                "runner_nnz",
            ]
        )
    head = _row([h for h, _, _ in COLS])
    print(head)
    print("-" * len(head), flush=True)
    for matrix in load_matrices(a.matrices):
        try:
            run(
                EXPRESSION,
                matrix,
                estimators=estimators,
                cohen_ks=cohen_ks,
                nthreads=nthreads,
                check=check,
                do_galley=not a.no_galley,
                result_file=a.out,
                timeout=a.timeout,
                reps=a.reps,
                modes=modes,
            )
        except Exception as e:  # keep the batch alive if one matrix OOMs/raises
            print(f"# {matrix['name']}: skipped ({type(e).__name__}: {e})", flush=True)
    print("-> " + a.out)


if __name__ == "__main__":
    main()
