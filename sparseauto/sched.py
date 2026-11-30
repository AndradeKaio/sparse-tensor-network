"""Generate a per-cell SparseAuto runner .cpp: run the cloned framework's OWN emitter
(no scheduler edits) and wrap its verbatim C++ schedule in a main() that loads our
op{k}.mtx/.tns operands and times A.compute(stmt). The schedule is chosen for the
measured sparsity (dims + pos from op0). Uses $SPARSEAUTO_FRAMEWORK (the clone); the
basket is the shipped test id if the kernel is one of the paper's, else the generated id.

Timing: the framework's compute() short-circuits after the first call (needsCompute
guard), so each timed rep first re-issues the tensor assignment(s) to reset the flag
(cheap, untimed), then times only the compute call(s).

  gen_cpp(einsum, fmt, datadir, N, nthreads) -> .cpp text (or None if no basket)
"""

import os, sys, re, glob, contextlib

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_FRAMEWORK = os.path.join(
    os.path.dirname(HERE), "sparseauto_schedules", "framework"
)
FRAMEWORK = os.environ.get("SPARSEAUTO_FRAMEWORK", DEFAULT_FRAMEWORK)
# gen_configs (this dir) + src.* (the framework) are imported inside the functions that
# use them: a local import is immune to an import-sorter hoisting it above these paths.
sys.path.insert(0, HERE)
sys.path.insert(0, FRAMEWORK)

ALLOWED_ELEMENT_SIZE = 2621440  # 50% of LLC, as in the artifact
SCHED_DIR = os.path.join(FRAMEWORK, "test_schedules")
_ASSIGN = re.compile(
    r"^\s*[A-Za-z_]\w*\([^=]*\)\s*=\s*[^=].*;\s*$"
)  # Tensor(idx..) = ...;


def _read_coords(datadir, k):
    """op{k}'s nonzero coordinates from .mtx / .tns -> (dims, coords). Sparse only."""
    mtx = os.path.join(datadir, f"op{k}.mtx")
    if os.path.exists(mtx):
        with open(mtx) as f:
            f.readline()
            line = f.readline()
            while line.startswith("%"):
                line = f.readline()
            r, c, nnz = (int(x) for x in line.split())
            coords = [
                tuple(int(x) - 1 for x in f.readline().split()[:2]) for _ in range(nnz)
            ]
            return [r, c], coords
    with open(os.path.join(datadir, f"op{k}.tns")) as f:
        int(f.readline())
        dims = [int(x) for x in f.readline().split()]
        coords = [tuple(int(x) - 1 for x in ln.split()[:-1]) for ln in f if ln.strip()]
        return dims, coords


def _pos_all(datadir, operands, fmts):
    """Measure avg nnz-per-fiber for every sparse level across ALL operands, keyed by
    index name (jpos, kpos, ...). First occurrence wins if an index is sparse in several
    operands. The shipped kernels only have op0 sparse; multi-sparse needs all of them."""
    import gen_configs as G

    pos = {}
    for k, (op, ff) in enumerate(zip(operands, fmts)):
        levels = G._per_level(ff, len(op))
        if "s" not in levels:
            continue
        dims, coords = _read_coords(datadir, k)
        nparent = dims[0]
        for d in range(1, len(op)):
            this = len(set(c[: d + 1] for c in coords))
            if levels[d] == "s":
                pos.setdefault(op[d] + "pos", max(1, round(this / max(1, nparent))))
            nparent = this
    return pos


def _pick_config(einsum, fmt, datadir, N, nthreads):
    import gen_configs as G
    from src.file_storing import read_baskets_from_json, read_json
    from src.generate_taco_schedule import UnfusedConfigToTacoVisitor

    name = G.basket_name(einsum, fmt)
    jsons = glob.glob(os.path.join(SCHED_DIR, f"{name}_*_pruning.json"))
    if not jsons:
        return None
    path = sorted(jsons, key=lambda p: "_with_z3_" not in p)[0]  # prefer z3-pruned
    with contextlib.redirect_stdout(open(os.devnull, "w")):
        if "_with_z3_" in os.path.basename(path):  # sparsity-dependent selection
            lhs = einsum.split("->")[0].split(",")
            dims = {c: N for c in set(c for c in einsum if c.isalpha())}
            dims.update(_pos_all(datadir, lhs, fmt.split(",")))
            baskets, tacc = read_baskets_from_json(path)
            _, _, best = baskets.filter_with_final_constraints(
                dims, ALLOWED_ELEMENT_SIZE
            )
            c = best[2][0]
        else:  # fixed config list
            cfgs, tacc = read_json(path, with_accesses=True)
            c = cfgs[0]
        vis = UnfusedConfigToTacoVisitor(
            name, tacc, c.original_idx_perm, None, nthreads
        )
        vis.visit(c)
        block = vis.get_combined_schedule()
        execute = vis.get_execute_commands()
    block = "\n".join(ln for ln in block.splitlines() if "cout" not in ln)
    return c, tacc, block, execute


_TMPL = r"""#include "taco.h"
#include "sa_load.hpp"
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <vector>
using namespace taco;
using namespace std;
static double now_ms(){{ using namespace std::chrono;
  return duration<double,std::milli>(steady_clock::now().time_since_epoch()).count(); }}
int main(int argc, char** argv){{
  std::string dir = argv[1];
  int K = argc>2 ? atoi(argv[2]) : 10;
  int nthreads = getenv("OMP_NUM_THREADS") ? atoi(getenv("OMP_NUM_THREADS")) : 1;
  taco_set_num_threads(nthreads);
  taco_set_parallel_schedule(ParallelSchedule::Static, 64);
  IndexVar {ivdecl};
{loads}
  Tensor<double> A("A", {{{outdims}}}, Format{{{outfmt}}});
{block}
  stmt = stmt.concretize();
  A.compile(stmt);
  A.assemble();
{execute_warm}
  {{ std::ofstream of(dir+"/R_sparselnr.bin", std::ios::binary);
     of.write((const char*)A.getTacoTensorT()->vals, (size_t){osz}*8); }}
  for (int r=0;r<K;++r){{
{reissue}
    double t0=now_ms();
{execute}
    double dt=now_ms()-t0;
    std::printf("%.4f %.4f %.4f\n", 0.0, dt, dt);  // dense out: symbolic 0
  }}
}}
"""


LAST_PICK_MS = 0.0  # time of the last schedule selection (the SparseAuto optimizer)


def gen_cpp(einsum, fmt, datadir, N, nthreads=1):
    import time
    import gen_configs  # noqa: F401  (warm the framework import outside the timed region
    import src.file_storing  # noqa: F401   so plan_ms is selection cost, not import cost)
    import src.generate_taco_schedule  # noqa: F401

    global LAST_PICK_MS
    t0 = time.perf_counter()
    r = _pick_config(einsum, fmt, datadir, N, nthreads)
    LAST_PICK_MS = (time.perf_counter() - t0) * 1000.0
    if r is None:
        return None
    c, tacc, block, execute = r
    lhs = einsum.split("->")[0].split(",")
    out = einsum.split("->")[1]
    idxs = sorted(set(ch for ch in einsum if ch.isalpha()))
    names = list(c.expr)  # op{k} -> config tensor name (B,C,D,...)
    loads = "\n".join(
        f'  Tensor<double> {names[k]} = saload::load(dir,{k},"{lhs[k]}","{names[k]}");'
        for k in range(len(lhs))
    )
    reissue = "\n".join(
        "    " + ln.strip() for ln in block.splitlines() if _ASSIGN.match(ln)
    )
    ind = lambda s: "    " + s.strip().replace("\n", "\n    ")
    return _TMPL.format(
        ivdecl=", ".join(f'{ch}("{ch}")' for ch in idxs),
        loads=loads,
        outdims=", ".join(str(N) for _ in out),
        outfmt=", ".join("Dense" for _ in out),
        block=block,
        osz=N ** len(out),
        execute_warm="  " + execute.strip().replace("\n", "\n  "),
        reissue=reissue,
        execute=ind(execute),
    )


if __name__ == "__main__":  # CLI: --cpp einsum fmt datadir N [nthreads]
    cpp = gen_cpp(
        sys.argv[2],
        sys.argv[3],
        sys.argv[4],
        int(sys.argv[5]),
        int(sys.argv[6]) if len(sys.argv) > 6 else 1,
    )
    print(f"PICK_MS {LAST_PICK_MS:.4f}", file=sys.stderr)  # optimizer (selection) time
    print(cpp if cpp else "", end="")
