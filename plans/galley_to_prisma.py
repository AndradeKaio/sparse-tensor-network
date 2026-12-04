#!/usr/bin/env python3
"""Lift Galley's physical plans into prisma plan-IR JSON (prisma_plans_v1_all.json
schema), with the transpositions Galley inserts made explicit `ij->ji` nodes, so
Galley and prisma plans can be diffed node-for-node.

Pipeline: generate the SHARED PBM2 inputs for each (expression, N, density), dump
Galley's physical plan for all cells in ONE julia process (galley_dump.jl), parse
each with galley_parse, and write plans/galley_plans_v1_all.json.

  usage: galley_to_prisma.py [--sizes 128] [--dens 0.1,0.01,0.001]
                             [--exprs name,name] [--out plans/galley_plans_v1_all.json]
"""
import os, sys, csv, json, argparse, subprocess
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))     # .../einsum/plans
EIN = os.path.dirname(HERE)                            # .../einsum
ROOT = os.path.dirname(os.path.dirname(HERE))          # prisma-bench
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)
from common import pbm
from galley_parse import parse_physical_plan, render

JULIA = os.environ.get("JULIA", "julia")
DUMP = os.path.join(EIN, "galley_dump.jl")


def perlevel(op, scalar):               # 's' -> dense-outer/sparse-inner, 'd' -> all dense
    return ("d" + "s" * (len(op) - 1)) if scalar == "s" else "d" * len(op)


def gen_inputs(datadir, ops, formats, N, D, seed=7):
    """Write op*.pbm (same generator as bench_modes: seed 7, sparse = Bernoulli(D))."""
    os.makedirs(datadir, exist_ok=True)
    rng = np.random.default_rng(seed)
    for i, (o, fmt) in enumerate(zip(ops, formats)):
        shp = (N,) * len(o)
        A = ((rng.random(shp) < D).astype(float) * rng.uniform(1, 2, shp)
             if "s" in fmt else rng.uniform(1, 2, shp))
        pbm.write(os.path.join(datadir, f"op{i}.pbm"), A, fmt)


def read_exprs(path):
    out = []
    for line in open(path):
        if line.startswith("#") or not line.strip():
            continue
        einsum, fmt = next(csv.reader([line]))[:2]   # (expression, format); no name
        einsum, fmt = einsum.strip(), fmt.strip()
        ops = einsum.split("->")[0].split(",")
        # per-level format (comma-separated); legacy per-operand 's'/'d' still ok
        formats = (fmt.split(",") if "," in fmt
                   else [perlevel(o, fmt[i]) for i, o in enumerate(ops)])
        scalar = "".join("s" if "s" in p else "d" for p in formats)
        slug = einsum.replace("->", "-").replace(",", "_") + "__" + "".join(formats)
        out.append(dict(slug=slug, einsum=einsum, operands=ops,
                        output=einsum.split("->")[1].strip(), scalar_fmt=scalar,
                        formats=formats))
    return out


def split_blocks(text):
    """-> {tag: block_text} for each '#### PLAN tag #### ... #### END tag ####'."""
    out, i = {}, 0
    while True:
        s = text.find("#### PLAN ", i)
        if s < 0:
            break
        tag = text[s + 10:text.find(" ####", s)].strip()
        e = text.find(f"#### END {tag} ####", s)
        out[tag] = text[s:e if e > 0 else len(text)]
        i = e + 1 if e > 0 else len(text)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sizes", default="128")
    ap.add_argument("--dens", default="0.1,0.01,0.001")
    ap.add_argument("--exprs", default="")
    ap.add_argument("--datadir", default=os.path.join(EIN, "temp"))
    ap.add_argument("--out", default=os.path.join(HERE, "galley_plans_v1_all.json"))
    a = ap.parse_args()
    NS = [int(x) for x in a.sizes.split(",")]
    DS = [float(x) for x in a.dens.split(",")]
    exprs = read_exprs(os.path.join(EIN, "expressions.csv"))
    if a.exprs:
        want = set(a.exprs.split(","))
        exprs = [e for e in exprs if e["slug"] in want]

    # 1) generate inputs + a jobs manifest (tag|datadir|einsum|N)
    jobs, meta = [], {}
    for e in exprs:
        for N in NS:
            for d in DS:
                dd = os.path.join(a.datadir, f"{e['slug']}_N{N}_d{d}")
                gen_inputs(dd, e["operands"], e["formats"], N, d)
                tag = f"{e['slug']}__N{N}__d{d}"
                jobs.append(f"{tag}|{dd}|{e['einsum']}|{N}")
                meta[tag] = (e, N, d)
    jobfile = os.path.join(a.datadir, "galley_dump_jobs.txt")
    open(jobfile, "w").write("\n".join(jobs) + "\n")
    print(f"[galley] dumping {len(jobs)} plans via one julia process...", flush=True)

    # 2) one julia process dumps every plan
    pr = subprocess.run([JULIA, DUMP, jobfile], stdout=subprocess.PIPE,
                        stderr=subprocess.STDOUT, text=True)
    blocks = split_blocks(pr.stdout)

    # 3) parse each block into prisma plan-IR
    out = []
    for tag, (e, N, d) in meta.items():
        blk = blocks.get(tag, "")
        if "Physical Plan" not in blk:
            print(f"  {tag}: FAIL (no plan: {blk[blk.find('ERROR'):][:80] or 'missing'})")
            out.append(dict(name=e["slug"], einsum=e["einsum"], operands=e["operands"],
                            output=e["output"], formats=e["formats"],
                            dims={c: N for c in sorted(set(e["einsum"]) & set("ijklmno"))},
                            planner="galley", estimator="galley-faq", cost=None,
                            density=d, plan="", nodes=[], config=f"N{N}_d{d}",
                            status="FAIL"))
            continue
        ninputs, nodes = parse_physical_plan(blk, e["operands"], e["output"])
        ntr = sum(1 for nd in nodes if nd["contract"] is None)
        out.append(dict(name=e["slug"], origin="galley", einsum=e["einsum"],
                        operands=e["operands"], output=e["output"], formats=e["formats"],
                        dims={c: N for c in sorted(set(e["einsum"]) & set("ijklmno"))},
                        planner="galley", estimator="galley-faq", cost=None, density=d,
                        plan=render(nodes, ninputs, e["operands"]), nodes=nodes,
                        transposes=ntr, config=f"N{N}_d{d}", status="ok"))
        print(f"  {tag}: {ntr} transpose(s) | {render(nodes, ninputs, e["operands"])}")

    json.dump(out, open(a.out, "w"), indent=1)
    print(f"-> {a.out}  ({len(out)} plans)")


if __name__ == "__main__":
    main()
