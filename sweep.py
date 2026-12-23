#!/usr/bin/env python3
import os, sys, re, csv, json, tempfile, argparse, subprocess, time
from datetime import datetime
import numpy as np
from common import mtx_tns as mt

HERE = os.path.dirname(os.path.abspath(__file__))
BENCH = HERE
RUN = os.environ.get("RUN_PRISMA", os.path.join(HERE, "build", "einsum_run_prisma"))
LLVM_LIB = os.environ.get("LLVM_LIB", "/usr/lib/llvm-21/lib")
GALLEY = os.environ.get("RUN_GALLEY", os.path.join(HERE, "runners", "galley_bench.jl"))
JULIA = os.environ.get("JULIA", "julia")
TACO = os.environ.get("RUN_TACO", os.path.join(HERE, "build", "taco_runner"))
SPARSEAUTO_LIB = os.environ.get("SPARSEAUTO_LIB", "/tmp/SparseLNR/build/lib")
SPLNR_BUILD = os.path.dirname(SPARSEAUTO_LIB)
SPLNR_ROOT = os.path.dirname(SPLNR_BUILD)
SPARSEAUTO_DIR = os.path.join(HERE, "runners", "sparseauto")
SPARSEAUTO_SCHED = os.path.join(SPARSEAUTO_DIR, "sched.py")
sys.path.insert(0, SPARSEAUTO_DIR)
import build_baskets as SA  # ensure_basket() + gen_configs; needs SPARSEAUTO_DIR on path


SPARSEAUTO_SUPPORTED = set()
SPARSEAUTO_BASKET_TIMEOUT = int(os.environ.get("SPARSEAUTO_BASKET_TIMEOUT", "900"))
MEMWRAP = os.path.join(HERE, "common/memwrap.py")
ORACLE_CACHE = os.environ.get("PRISMA_CACHE_DIR", "/tmp/prisma-bench/dense-data")
sys.path.insert(0, BENCH)

try:
    sys.path.insert(0, os.path.join(HERE, "common", "plans"))
    from prisma_parse import parse_summary as _prisma_parse
    from galley_parse import (
        parse_physical_plan as _galley_parse,
        render as _galley_render,
    )

    _HAVE_PLAN_PARSERS = True
except ImportError:
    _prisma_parse = _galley_parse = _galley_render = None
    _HAVE_PLAN_PARSERS = False


class StatusTable:
    """Live, aligned status table for the sweep: one row per completed run."""

    COLS = [  # (header, width, align)
        ("name", 16, "<"),
        ("expression", 22, "<"),
        ("runner", 21, "<"),
        ("density", 9, ">"),
        ("n", 6, ">"),
        ("threads", 7, ">"),
        ("time(ms)", 10, ">"),
        ("mem(MB)", 8, ">"),
        ("status", 12, "<"),
        ("run", 9, ">"),
    ]

    def __init__(self, total=0, enabled=True):
        self.total = total
        self.enabled = enabled
        self.n = 0

    def _fmt(self, vals):
        return "  ".join(f"{str(v):{a}{w}}" for v, (_, w, a) in zip(vals, self.COLS))

    def header(self):
        if not self.enabled:
            return
        head = self._fmt([h for h, _, _ in self.COLS])
        print(head)
        print("-" * len(head), flush=True)

    def row(self, name, expr, runner, N, density, threads, time_ms, mem_mb, status):
        self.n += 1
        if not self.enabled:
            return
        t = f"{time_ms:.4f}" if time_ms == time_ms else "-"  # nan -> "-"
        m = mem_mb if mem_mb not in (None, "") else "-"
        run = f"{self.n}/{self.total}" if self.total else str(self.n)
        print(
            self._fmt([name, expr, runner, density, N, threads, t, m, status, run]),
            flush=True,
        )


def _plan_entry(e, N, d, planner, estimator, cost, plan_str, nodes, status="ok"):
    """One plan record in the shared plan-IR schema (prisma_plans_v1_all.json)."""
    idx = sorted(set(c for c in e["einsum"] if c.isalpha()))
    return dict(
        name=e["slug"],
        einsum=e["einsum"],
        operands=e["operands"],
        output=e["output"],
        formats=e["formats"],
        dims={c: N for c in idx},
        planner=planner,
        estimator=estimator,
        cost=cost,
        density=d,
        plan=plan_str,
        nodes=nodes,
        config=f"N{N}_d{d}",
        status=status,
    )


def _load_store(path):
    """key (name, config, estimator) -> entry; lets repeated sweeps accumulate."""
    if os.path.exists(path):
        try:
            return {
                (x["name"], x["config"], x.get("estimator")): x
                for x in json.load(open(path))
            }
        except Exception:
            return {}
    return {}


def _wrap(cmd):
    """Prefix a command with memwrap so its peak RSS is reported on stderr."""
    return [sys.executable, MEMWRAP, *cmd]


def _mem_kb(stderr_text):
    """Peak RSS in KB that memwrap printed on the child's stderr, or None."""
    for ln in (stderr_text or "").splitlines():
        if ln.startswith("__MEM_KB__"):
            try:
                return int(ln.split()[1])
            except (IndexError, ValueError):
                return None
    return None


def _splnr_compile(cpp_path, bin_path):
    """g++-compile one generated SparseAuto cell against the SparseLNR libtaco.
    Returns (ok, stderr)."""
    cmd = [
        "g++",
        "-std=c++17",
        "-O3",
        "-fopenmp",
        f"-I{os.path.join(SPLNR_ROOT, 'include')}",
        f"-I{os.path.join(SPLNR_BUILD, 'include')}",
        f"-I{SPARSEAUTO_DIR}",  # sa_load.hpp (-> ../../common)
        cpp_path,
        "-o",
        bin_path,
        f"-L{SPARSEAUTO_LIB}",
        "-ltaco",
        f"-Wl,-rpath,{SPARSEAUTO_LIB}",
        "-ldl",
    ]
    pr = subprocess.run(
        cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=600
    )
    return pr.returncode == 0, pr.stderr


def _slug(einsum, fmt):
    """Filesystem/key-safe identity for a row from its (einsum, format)."""
    e = einsum.replace("->", "-").replace(",", "_").replace(" ", "")
    return e + "__" + fmt.replace(",", "")


PRISMA_MODES = {
    "prisma": {},
}


def env(th):
    ld = ":".join(
        [
            LLVM_LIB,
            "/usr/lib/x86_64-linux-gnu",
            "/lib/aarch64-linux-gnu",
            os.environ.get("LD_LIBRARY_PATH", ""),
        ]
    )
    return {
        **os.environ,
        "OPENBLAS_NUM_THREADS": str(th),
        "OMP_NUM_THREADS": str(th),
        "LD_LIBRARY_PATH": ld,
    }


def julia_env(th):
    e = {**os.environ, "OPENBLAS_NUM_THREADS": str(th), "OMP_NUM_THREADS": str(th)}
    e.pop("LD_LIBRARY_PATH", None)
    return e


def _f(x):
    try:
        return float(x)
    except ValueError:
        return None


def gen_inputs(datadir, e, N, D, seed=7):
    rng = np.random.default_rng(seed)
    dense = []
    for i, (o, fmt) in enumerate(zip(e["operands"], e["formats"])):
        shp = (N,) * len(o)
        A = (
            (rng.random(shp) < D).astype(float) * rng.uniform(1, 2, shp)
            if "s" in fmt
            else rng.uniform(1, 2, shp)
        )
        dense.append(A)
        mt.write(os.path.join(datadir, f"op{i}"), A, sparse=("s" in fmt))
    return dense


def run_galley(datadir, einsum, N, th, reps, timeout=1800):
    rbin = os.path.join(datadir, "R_galley.bin")
    if os.path.exists(rbin):
        os.remove(rbin)
    try:
        pr = subprocess.run(
            _wrap(
                [
                    JULIA,
                    f"--threads={th}",
                    GALLEY,
                    datadir,
                    einsum,
                    str(N),
                    str(reps),
                ]
            ),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            env=julia_env(th),
            timeout=timeout,
        )
    except subprocess.TimeoutExpired:
        return None, [], "timeout", None, ""
    except FileNotFoundError:
        return None, [], "nojulia", None, ""
    ts = []
    for ln in pr.stdout.splitlines():
        if ln.startswith("GALLEY_MS"):
            v = _f(ln.split()[-1])
            if v is not None:
                ts.append(v)
    mem = _mem_kb(pr.stderr)
    m = re.search(r"PLAN_MS\s+([\d.eE+-]+)", pr.stderr or "")  # galley optimizer time
    plan_ms = m.group(1) if m else ""
    R = np.fromfile(rbin) if os.path.exists(rbin) else None
    return R, ts, ("ok" if pr.returncode == 0 else f"rc{pr.returncode}"), mem, plan_ms


def run_taco(datadir, einsum, N, th, reps, timeout=1800):
    # TACO returns (symbolic, compute, total)
    # All outputs are forced to be dense to avoid unsupported sparse outputs
    rbin = os.path.join(datadir, "R_taco.bin")
    if os.path.exists(rbin):
        os.remove(rbin)
    try:
        pr = subprocess.run(
            _wrap([TACO, datadir, einsum, str(N), str(reps)]),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            env=env(th),
            timeout=timeout,
        )
    except subprocess.TimeoutExpired:
        return None, [], "timeout", None
    except FileNotFoundError:
        return None, [], "notaco", None
    triples = []
    for ln in pr.stdout.splitlines():
        nums = [v for v in (_f(x) for x in ln.split()) if v is not None]
        if len(nums) >= 3:
            triples.append((nums[0], nums[1], nums[2]))
        elif len(nums) == 1:
            triples.append((0.0, nums[0], nums[0]))
    R = np.fromfile(rbin) if os.path.exists(rbin) else None
    return (
        R,
        triples,
        ("ok" if pr.returncode == 0 else f"rc{pr.returncode}"),
        _mem_kb(pr.stderr),
    )


def sparseauto_env(th):
    return {
        **os.environ,
        "OMP_NUM_THREADS": str(th),
        "LD_LIBRARY_PATH": ":".join(
            [SPARSEAUTO_LIB, os.environ.get("LD_LIBRARY_PATH", "")]
        ),
    }


def run_sparseauto(datadir, einsum, fmt, N, th, reps, timeout=1800):
    """Run SparseAuto on this cell with ITS own optimizer-chosen schedule, compiled per
    cell. Lazily builds the schedule basket via the cloned framework (shipped kernels are
    reused), measures the optimizer time (schedule selection) as plan_ms, then compiles
    and times the kernel. Returns (R, triples, status, plan_ms)."""
    variant = "par" if th > 1 else "ser"
    cpp_path = os.path.join(datadir, f"sa_{variant}.cpp")
    bin_path = os.path.join(datadir, f"sa_{variant}")
    plan_path = os.path.join(datadir, "sa_plan_ms.txt")
    if not os.path.exists(bin_path):
        _t0 = time.perf_counter()
        ok, st = SA.ensure_basket(einsum, fmt, timeout=SPARSEAUTO_BASKET_TIMEOUT)
        enum_ms = (time.perf_counter() - _t0) * 1000.0
        if not ok:
            return (
                None,
                [],
                st,
                "",
                None,
            )  # no basket (enum_timeout / *_rc1 / shipped-missing)
        try:  # artifact scheduler+emitter -> .cpp (PICK_MS on stderr = optimizer time)
            sp = subprocess.run(
                [
                    sys.executable,
                    "-I",
                    SPARSEAUTO_SCHED,
                    "--cpp",
                    einsum,
                    fmt,
                    datadir,
                    str(N),
                    str(th),
                ],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                timeout=300,
            )
        except Exception:
            return None, [], "noschedule", "", None
        if not sp.stdout.strip():
            return None, [], "unsupported", "", None
        m = re.search(r"PICK_MS\s+([\d.]+)", sp.stderr)
        pick_ms = float(m.group(1)) if m else 0.0
        with open(plan_path, "w") as f:
            f.write(f"{enum_ms + pick_ms:.4f}")
        with open(os.path.join(datadir, "sa_plan_breakdown.txt"), "w") as f:
            f.write(
                f"status={st} enum_ms={enum_ms:.4f} select_ms={pick_ms:.4f} "
                f"total_ms={enum_ms + pick_ms:.4f}"
            )
        with open(cpp_path, "w") as f:
            f.write(sp.stdout)
        try:
            ok, err = _splnr_compile(cpp_path, bin_path)
        except subprocess.TimeoutExpired:
            return None, [], "buildtimeout", "", None
        if not ok:
            with open(os.path.join(datadir, f"sa_{variant}.build.err"), "w") as f:
                f.write(err)
            return None, [], "buildfail", "", None
    plan_ms = open(plan_path).read().strip() if os.path.exists(plan_path) else ""
    rbin = os.path.join(datadir, "R_sparselnr.bin")
    if os.path.exists(rbin):
        os.remove(rbin)
    try:
        pr = subprocess.run(
            _wrap([bin_path, datadir, str(reps)]),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            env=sparseauto_env(th),
            timeout=timeout,
        )
    except subprocess.TimeoutExpired:
        return None, [], "timeout", plan_ms, None
    except FileNotFoundError:
        return None, [], "nosparseauto", plan_ms, None
    triples = []
    for ln in pr.stdout.splitlines():
        nums = [v for v in (_f(x) for x in ln.split()) if v is not None]
        if len(nums) >= 3:
            triples.append((nums[0], nums[1], nums[2]))
        elif len(nums) == 1:
            triples.append((0.0, nums[0], nums[0]))
    R = np.fromfile(rbin) if os.path.exists(rbin) else None
    return (
        R,
        triples,
        ("ok" if pr.returncode == 0 else f"rc{pr.returncode}"),
        plan_ms,
        _mem_kb(pr.stderr),
    )


def oracle_of(e, dense):
    return np.asarray(np.einsum(e["einsum"], *dense, optimize=True), float).ravel()


def cached_oracle(e, dense, N, D, seed=7):
    # oracle_of, cached on disk by (slug, N, density, seed).
    if os.environ.get("PRISMA_NO_CACHE"):
        return oracle_of(e, dense)
    key = f"{e['slug']}_N{N}_d{D}_s{seed}"
    npy = os.path.join(ORACLE_CACHE, key + ".npy")
    sigp = os.path.join(ORACLE_CACHE, key + ".sig")
    sig = ",".join(f"{float(a.sum()):.10e}" for a in dense)
    try:
        if os.path.exists(npy) and os.path.exists(sigp) and open(sigp).read() == sig:
            return np.load(npy)
    except Exception:
        pass  # unreadable/corrupt cache -> recompute
    ref = oracle_of(e, dense)
    try:
        os.makedirs(ORACLE_CACHE, exist_ok=True)
        np.save(npy, ref)
        with open(sigp, "w") as f:
            f.write(sig)
    except Exception:
        pass  # non-writable cache dir -> still return the fresh result
    return ref


def read_exprs(path):
    out = []
    for line in open(path):
        if line.startswith("#") or not line.strip():
            continue
        fields = next(csv.reader([line]))
        if fields[0].strip().lower() == "expression":
            continue  # header row (expression,format,origin,name)
        einsum, fmt = fields[0].strip(), fields[1].strip()
        name = (
            fields[3].strip()
            if len(fields) > 3 and fields[3].strip()
            else _slug(einsum, fmt)
        )
        ops = einsum.split("->")[0].split(",")
        perlevel = (
            fmt.split(",")
            if "," in fmt
            else [
                "d" + "s" * (len(o) - 1) if fmt[i] == "s" else "d" * len(o)
                for i, o in enumerate(ops)
            ]
        )
        scalar = "".join("s" if "s" in p else "d" for p in perlevel)
        out.append(
            {
                "slug": _slug(einsum, ",".join(perlevel)),
                "name": name,
                "einsum": einsum,
                "operands": ops,
                "output": einsum.split("->")[1].strip(),
                "scalar_fmt": scalar,
                "formats": perlevel,
            }
        )
    return out


def run_prisma_one(
    datadir, einsum, formats, N, th, reps, extra_env, verify=True, timeout=1800
):
    rbin = os.path.join(datadir, "R_prisma.bin")
    if os.path.exists(rbin):
        os.remove(rbin)
    e = env(th)
    cmd = [
        RUN,
        "--data",
        datadir,
        "--expr",
        einsum,
        "--formats",
        formats,
        "--n",
        str(N),
        "--reps",
        str(reps),
        "--threads",
        str(th),
    ]
    if verify:
        cmd += ["--verify"]
    if extra_env.get("ESTIMATOR") == "cohen":
        cmd += ["--estimator", "cohen"]
    try:
        pr = subprocess.run(
            _wrap(cmd),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            env=e,
            timeout=timeout,
        )
    except subprocess.TimeoutExpired:
        return None, [], "timeout", "", "", None, None
    # Uniform rule: compute = total - symbolic.
    triples = []
    for ln in pr.stdout.splitlines():
        nums = [v for v in (_f(x) for x in ln.split()) if v is not None]
        if len(nums) >= 3:
            triples.append((nums[0], nums[1], nums[2]))
        elif len(nums) == 1:
            triples.append((0.0, nums[0], nums[0]))
    R = np.fromfile(rbin) if os.path.exists(rbin) else None
    summary, plan_ms, cost = "", "", None
    for ln in pr.stderr.splitlines():
        if "summary:" in ln:
            summary = ln.split("summary:", 1)[1].strip()
        if "plan_ms=" in ln:
            plan_ms = ln.split("plan_ms=", 1)[1].strip()
        if "cost=" in ln:
            cost = _f(ln.split("cost=", 1)[1].split(",", 1)[0])
    st = "ok" if pr.returncode == 0 else f"rc{pr.returncode}"
    return R, triples, st, summary, plan_ms, cost, _mem_kb(pr.stderr)


def dims_str(e, N):
    idx = sorted(set(c for c in e["einsum"] if c.isalpha()))
    return ",".join(f"{c}={N}" for c in idx)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sizes", default="128,256,512")
    ap.add_argument("--dens", default="0.1,0.01,0.001")
    ap.add_argument("--threads", default="1,8,16")
    ap.add_argument(
        "--galley-single-thread",
        default="true",
        help="galley has no parallel execution; run it once (single thread) "
        "instead of at every --threads value. Default true.",
    )
    ap.add_argument("--reps", type=int, default=10)
    ap.add_argument(
        "--modes",
        default="prisma,galley,taco,sparseauto",
    )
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
    ap.add_argument(
        "--expr-file",
        default=os.path.join(HERE, "expressions.csv"),
        help="expressions CSV to run (default: the full sweep set)",
    )
    ap.add_argument("--out", default=os.path.join(HERE, "results.csv"))
    # scratch (generated inputs, per-cell kernels, R_*.bin) lives in the OS temp dir,
    # never under the repo -- override with --datadir if you want it elsewhere.
    ap.add_argument(
        "--datadir", default=os.path.join(tempfile.gettempdir(), "prisma-bench-einsum")
    )
    ap.add_argument(
        "--save-plans",
        action="store_true",
        help="append each config's plan-IR to prisma.json/galley.json (for cross-"
        "planner plan diffing; taco/sparselnr have no planner). Off by default.",
    )
    run_sweep(ap.parse_args())


def run_sweep(a):
    NS = [int(x) for x in a.sizes.split(",")]
    DS = [float(x) for x in a.dens.split(",")]
    THS = [int(x) for x in a.threads.split(",")]
    galley_single = str(a.galley_single_thread).lower() in ("1", "true", "yes")
    galley_th = 1 if 1 in THS else THS[0]  # the single-thread run galley gets
    modes = a.modes.split(",")

    est_env = {"ESTIMATOR": "cohen"} if a.estimator == "cohen" else {}
    est_label = "cohen" if a.estimator == "cohen" else "full-dc"
    check = a.check.lower() in ("1", "true", "yes")
    exprs = read_exprs(a.expr_file)

    # plan JSONs (next to results.csv), only with --save-plans: one entry per new
    # config, appended so prisma & galley plans can be diffed. taco/sparselnr have
    # no planner -> none. galley dumps its physical plan only when SAVE_PLANS is set.
    # TODO: create a parser to dump sparseauto plans into `sparseauto.json`.
    save_plans = a.save_plans and _HAVE_PLAN_PARSERS
    if a.save_plans and not _HAVE_PLAN_PARSERS:
        print("  [warn] --save-plans ignored: plans/ parser modules not present")
    if save_plans:
        os.environ["SAVE_PLANS"] = "1"  # tells galley_bench.jl to dump its plan
    outdir = os.path.dirname(os.path.abspath(a.out))
    prisma_json = os.path.join(outdir, "prisma.json")
    galley_json = os.path.join(outdir, "galley.json")
    pstore = _load_store(prisma_json) if save_plans else {}
    gstore = _load_store(galley_json) if save_plans else {}

    output_file = a.out
    os.makedirs(os.path.dirname(os.path.abspath(output_file)), exist_ok=True)
    f = open(output_file, "w", newline="")
    w = csv.writer(f)
    f.write(f"# {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
    w.writerow(
        [
            "run",
            "compiler",
            "name",
            "estimator",
            "expression",
            "format",
            "threads",
            "density",
            "dimensions",
            "summary",
            "plan_ms",
            "symbolic",
            "compute",
            "total",
            "status",
            "peak_rss_mb",
        ]
    )

    # Every mode attempts every cell; a sparseauto cell whose basket can't be built is
    # recorded FAIL by run_sparseauto (its optimizer time is measured per cell, not in a
    # separate pre-pass).
    def will_run(e, m):
        return True

    total = len(exprs) * len(NS) * len(DS) * len(modes) * len(THS)
    table = StatusTable(total=total, enabled=True)
    table.header()

    for e in exprs:
        for N in NS:
            dims = dims_str(e, N)
            for d in DS:
                dd = os.path.join(a.datadir, f"{e['slug']}_N{N}_d{d}")
                os.makedirs(dd, exist_ok=True)
                dense = gen_inputs(dd, e, N, d)
                ref = cached_oracle(e, dense, N, d) if check else None
                for m in modes:
                    for th in THS:
                        if not will_run(e, m):
                            continue  # skipped (e.g. sparseauto, no schedule) -> no row
                        if m == "galley" and galley_single and th != galley_th:
                            continue  # galley is single-threaded; run it once only
                        if m == "galley":
                            R, ts, st, mem, plan_ms = run_galley(
                                dd,
                                e["einsum"],
                                N,
                                th,
                                a.reps,
                                a.timeout,
                            )
                            pstr = "galley"
                            triples = [(0.0, t, t) for t in ts]  # no symbolic phase
                            # capture galley's physical plan once per config
                            gkey = (e["slug"], f"N{N}_d{d}", "galley-faq")
                            pf = os.path.join(dd, "galley_plan.txt")
                            if save_plans and gkey not in gstore and os.path.exists(pf):
                                txt = open(pf).read()
                                if "Physical Plan" in txt:
                                    try:
                                        ni, nodes = _galley_parse(
                                            txt, e["operands"], e["output"]
                                        )
                                        gstore[gkey] = _plan_entry(
                                            e,
                                            N,
                                            d,
                                            "galley",
                                            "galley-faq",
                                            None,
                                            _galley_render(nodes, ni, e["operands"]),
                                            nodes,
                                        )
                                        json.dump(
                                            list(gstore.values()),
                                            open(galley_json, "w"),
                                            indent=1,
                                        )
                                    except Exception as ex:
                                        print(
                                            f"   [plan] galley parse failed: {ex}",
                                            flush=True,
                                        )
                        elif m == "taco":
                            R, triples, st, mem = run_taco(
                                dd,
                                e["einsum"],
                                N,
                                th,
                                a.reps,
                                a.timeout,
                            )
                            pstr = "taco"
                            plan_ms = ""
                        elif m == "sparseauto":
                            fmt = ",".join(e["formats"])
                            R, triples, st, plan_ms, mem = run_sparseauto(
                                dd, e["einsum"], fmt, N, th, a.reps, a.timeout
                            )
                            pstr = "sparseauto"  # plan_ms = SparseAuto optimizer time
                        else:
                            R, triples, st, pstr, plan_ms, pcost, mem = run_prisma_one(
                                dd,
                                e["einsum"],
                                ",".join(e["formats"]),
                                N,
                                th,
                                a.reps,
                                {**PRISMA_MODES[m], **est_env},
                                check,
                                a.timeout,
                            )
                            # capture prisma's plan once per (config, estimator)
                            pkey = (e["slug"], f"N{N}_d{d}", est_label)
                            if (
                                save_plans
                                and st == "ok"
                                and pstr
                                and pkey not in pstore
                            ):
                                try:
                                    ni, nodes = _prisma_parse(
                                        pstr, e["operands"], e["output"]
                                    )
                                    pstore[pkey] = _plan_entry(
                                        e,
                                        N,
                                        d,
                                        "prisma-v1",
                                        est_label,
                                        pcost,
                                        pstr,
                                        nodes,
                                    )
                                    json.dump(
                                        list(pstore.values()),
                                        open(prisma_json, "w"),
                                        indent=1,
                                    )
                                except Exception as ex:
                                    print(
                                        f"   [plan] prisma parse failed: {ex}",
                                        flush=True,
                                    )
                        # tag=None means success (write per-rep triples); else FAIL/TIMEOUT
                        if st == "timeout":
                            tag = "TIMEOUT"
                        elif st == "unsupported":
                            tag = (
                                "UNSUPPORTED"  # SparseLNR has no schedule for this expr
                            )
                        elif st != "ok" or not triples:
                            tag = "FAIL"
                        elif check and ref is not None:
                            if R is not None and R.size == max(ref.size, 1):
                                rel = np.abs(R - ref).max() / (
                                    np.abs(ref).max() + 1e-30
                                )
                                tag = None if rel < 1e-6 else "FAIL"
                            else:
                                tag = "FAIL"
                        else:
                            tag = None
                        est = est_label  # prisma planner's nnz estimator
                        if m == "galley":
                            est = "galley"
                        elif m == "taco":
                            est = "taco"
                        elif m == "sparseauto":
                            est = (
                                "sparseauto"  # no nnz estimator; its own autoscheduler
                            )
                        # explicit status column; every cell gets a row even on failure
                        status = tag.lower() if tag is not None else "ok"
                        mem_mb = round(mem / 1024.0, 1) if mem else ""
                        row = [
                            m,
                            e["name"],
                            est,
                            e["einsum"],
                            ",".join(e["formats"]),
                            th,
                            d,
                            dims,
                        ]
                        if tag is not None:
                            w.writerow(
                                [0] + row + [pstr, plan_ms, "", "", "", status, mem_mb]
                            )
                        else:
                            for ridx, (sy, co, to) in enumerate(triples):
                                w.writerow(
                                    [ridx]
                                    + row
                                    + [
                                        pstr,
                                        plan_ms,
                                        f"{sy:.4f}",
                                        f"{co:.4f}",
                                        f"{to:.4f}",
                                        status,
                                        mem_mb,
                                    ]
                                )
                        f.flush()
                        best = min((to for _, _, to in triples), default=float("nan"))
                        table.row(
                            e["name"], e["einsum"], m, N, d, th, best, mem_mb, status
                        )
    f.close()
    print("-> " + output_file)
    if pstore:
        print(f"-> {prisma_json}  ({len(pstore)} prisma plans)")
    if gstore:
        print(f"-> {galley_json}  ({len(gstore)} galley plans)")


if __name__ == "__main__":
    main()
