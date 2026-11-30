"""Ensure a SparseAuto schedule basket exists for a (einsum, format), by calling the
cloned framework's OWN pipeline (no edits to their code):

  gen_configs.write_config  ->  python -m src.main_store_json    (enumerate)
                            ->  python -m src.main_store_json_z3  (z3 prune)  ->  basket

Baskets land in $SPARSEAUTO_FRAMEWORK/test_schedules/. The 8 paper kernels already ship
there (see gen_configs.SHIPPED) and are never regenerated. bench_modes calls
ensure_basket() lazily before running a sparseauto cell.
"""

import os, sys, subprocess, argparse

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import gen_configs as G

# Default to the vendored framework for local runs; Docker sets SPARSEAUTO_FRAMEWORK.
DEFAULT_FRAMEWORK = os.path.join(
    os.path.dirname(HERE), "sparseauto_schedules", "framework"
)


def framework_dir():
    return os.environ.get("SPARSEAUTO_FRAMEWORK", DEFAULT_FRAMEWORK)


def _basket_glob(name, fw):
    import glob
    return glob.glob(os.path.join(fw, "test_schedules", f"{name}_*_pruning.json"))


def ensure_basket(einsum, fmt, fw=None, timeout=900, verbose=False):
    """Return (ok, status). Shipped or already-built -> ok. Otherwise generate it. A
    shipped kernel may ship as _with_z3 or _without_z3 (test8), so we glob for either."""
    fw = fw or framework_dir()
    if (einsum, fmt) in G.SHIPPED:
        return bool(_basket_glob(G.SHIPPED[(einsum, fmt)], fw)), "shipped"
    target = os.path.join(
        fw, "test_schedules", f"{G.basket_id(einsum, fmt)}_with_z3_pruning.json"
    )
    if os.path.exists(target):
        return True, "cached"
    G.write_config(einsum, fmt, os.path.join(fw, "test_configs"))
    os.makedirs(os.path.join(fw, "temporary_json"), exist_ok=True)
    bid = G.basket_id(einsum, fmt)
    out = None if verbose else subprocess.DEVNULL
    try:
        for mod, extra in (
            ("src.main_store_json", ["-o", "get_schedules_unfused"]),
            ("src.main_store_json_z3", []),
        ):
            pr = subprocess.run(
                [sys.executable, "-m", mod, "-f", f"{bid}.json", *extra],
                cwd=fw,
                stdout=out,
                stderr=out,
                timeout=timeout,
            )
            if pr.returncode != 0:
                return False, f"{mod.split('.')[-1]}_rc{pr.returncode}"
    except subprocess.TimeoutExpired:
        return False, "enum_timeout"
    return (os.path.exists(target), "built" if os.path.exists(target) else "no_basket")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default=G.DEFAULT_CSV)
    ap.add_argument("--timeout", type=int, default=900)
    ap.add_argument("--verbose", action="store_true")
    a = ap.parse_args()
    for einsum, fmt in G.read_rows(a.csv):
        ok, st = ensure_basket(einsum, fmt, timeout=a.timeout, verbose=a.verbose)
        print(f"  {'OK ' if ok else 'ERR'} {st:16} {G.basket_id(einsum, fmt)}")


if __name__ == "__main__":
    main()
