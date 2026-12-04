"""SparseAuto config + identity helpers. A config (one per expression) feeds the
cloned framework's src.main_store_json + src.main_store_json_z3 to produce a basket.

`tensor_idx_order_constraints` lists forbidden ordered index pairs per tensor: a sparse
level must stay inside every level above it, so each sparse level c forbids (c, m) for
every m above it. Output format is our choice (dense except the paper's sparse
SpTTM-SpTTM, whose basket ships with the artifact and is never generated here).
"""

import os, csv, json, argparse

HERE = os.path.dirname(os.path.abspath(__file__))
EINSUM = os.path.dirname(HERE)
DEFAULT_CSV = os.path.join(EINSUM, "expressions.csv")

# The 8 kernels whose z3-pruned baskets ship with the artifact (clone test_schedules/).
# (einsum, per-level input format) -> test id; we reuse these rather than regenerate.
SHIPPED = {
    ("ij,ik,jk,jl->il", "ds,dd,dd,dd"): "test3",
    ("ik,kj,kj,jl->il", "ds,dd,dd,dd"): "test7",
    ("ij,ik,jk,jl,lm->im", "ds,dd,dd,dd,dd"): "test4",
    ("ikl,lj,kj,jm->im", "dss,dd,dd,dd"): "test9",
    ("ijk,kl,lm->ijm", "dss,dd,dd"): "test6",
    ("ijk,kn,jm,il->lmn", "dss,dd,dd,dd"): "test2",
    ("ijk,km,jl->ilm", "dss,dd,dd"): "test5",
    ("ij,jk,kl->il", "ds,dd,dd"): "test8",
}
# basket_id -> per-level output format (d/s); unlisted = all-dense.
OUTPUT_FMT = {"ijk_kl_lm-ijm__dssdddd": "dsd"}
# NOTE: SDDMM's sampled output is logically sparse (ds), but SparseAuto's
# autoscheduler picks a dense-only schedule for it (reorder k outermost +
# parallelize(k, Atomics)); forcing Format{Dense,Sparse} then yields the right
# pattern but wrong values (append-ordered sparse output is incompatible with an
# atomic scatter over the contraction). SparseAuto has no workspace primitive to
# fix this, so its output stays dense here.


def basket_id(einsum, fmt):
    """Stable file identity for a (einsum, format) pair."""
    return einsum.replace("->", "-").replace(",", "_") + "__" + fmt.replace(",", "")


def basket_name(einsum, fmt):
    """The basket this cell uses: the shipped test id if any, else the generated id."""
    return SHIPPED.get((einsum, fmt), basket_id(einsum, fmt))


def _per_level(fmt_field, nd):
    f = fmt_field.strip()
    if len(f) == nd and set(f) <= {"d", "s"}:
        return list(f)
    return ["d"] + ["s"] * (nd - 1) if "s" in f else ["d"] * nd  # legacy scalar form


def _constraints(indices, levels):
    pairs = []
    for L, lv in enumerate(levels):
        if lv == "s":
            for M in range(L):
                pairs.append([indices[L], indices[M]])
    return pairs


def config_for(einsum, fmt):
    bid = basket_id(einsum, fmt)
    lhs, rhs = (einsum.split("->") + [""])[:2]
    operands = lhs.split(",")
    fmts = fmt.split(",")
    out_idx = list(rhs)
    out_levels = list(OUTPUT_FMT.get(bid, "d" * len(out_idx)))
    accesses = {"A": out_idx}
    constraints = {"A": _constraints(out_idx, out_levels)}
    for k, (op, ff) in enumerate(zip(operands, fmts)):
        name = chr(ord("B") + k)  # output A, inputs B, C, D, ...
        accesses[name] = list(op)
        constraints[name] = _constraints(list(op), _per_level(ff, len(op)))
    return {
        "accesses": accesses,
        "tensor_idx_order_constraints": constraints,
        "output_tensor": "A",
        "test_json_file": f"{bid}.json",
        "test_json_file_without_depth": f"{bid}_nodepth.json",
        "test_json_file_after_z3": f"{bid}_with_z3_pruning.json",
    }


def write_config(einsum, fmt, out_dir):
    """Write the config JSON into a framework test_configs/ dir; return (path, basket_id)."""
    bid = basket_id(einsum, fmt)
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, f"{bid}.json")
    with open(path, "w") as f:
        json.dump(config_for(einsum, fmt), f, indent=2)
    return path, bid


def read_rows(csv_path):
    rows = []
    for line in open(csv_path):
        if line.startswith("#") or not line.strip():
            continue
        parts = next(csv.reader([line]))
        rows.append((parts[0].strip(), parts[1].strip()))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default=DEFAULT_CSV)
    ap.add_argument("--out", required=True, help="framework test_configs/ dir")
    a = ap.parse_args()
    for einsum, fmt in read_rows(a.csv):
        _, bid = write_config(einsum, fmt, a.out)
        tag = "shipped" if (einsum, fmt) in SHIPPED else "generate"
        print(f"  {tag:8} {bid}")


if __name__ == "__main__":
    main()
