#!/usr/bin/env python3
"""Diff prisma plans against Galley plans (both in prisma plan-IR JSON). Matches
entries by (einsum, density) and reports where the contraction trees differ and how
many transpositions Galley inserts that prisma cannot emit.

  usage: compare_plans.py [prisma_plans_v1_all.json] [galley_plans_v1_all.json]
"""
import os, sys, json
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))


def load(p):
    return json.load(open(p))


def key(e):
    # einsum alone is ambiguous (chain3 and SpMM-SpMM share ij,jk,kl->il but differ
    # in operand formats), so the storage formats are part of the identity.
    return (e["einsum"], tuple(e.get("formats", [])), e.get("density"))


def main():
    pp = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "prisma_plans_v1_all.json")
    gp = sys.argv[2] if len(sys.argv) > 2 else os.path.join(HERE, "galley_plans_v1_all.json")
    prisma = load(pp)
    galley = load(gp)
    gmap = defaultdict(list)
    for e in galley:
        gmap[key(e)].append(e)

    print(f"{'einsum':22} {'d':>6}  {'same?':5} {'tr':>3}  prisma  vs  galley")
    print("-" * 100)
    n_same = n_diff = n_unmatched = 0
    for pe in prisma:
        gs = gmap.get(key(pe))
        if not gs:
            n_unmatched += 1
            print(f"{pe['einsum']:22} {str(pe.get('density')):>6}  (no galley plan at this density)")
            continue
        ge = gs[0]
        pplan = pe.get("plan", "")
        gplan = ge.get("plan", "")
        ntr = ge.get("transposes", sum(1 for nd in ge.get("nodes", [])
                                       if nd.get("contract") is None))
        # structural same = same contraction tree ignoring transposes/formats:
        # compare the operand-grouping of each contraction node
        same = _same_tree(pe, ge)
        n_same += same
        n_diff += not same
        tag = "same" if same else "DIFF"
        print(f"{pe['einsum']:22} {str(pe.get('density')):>6}  {tag:5} {ntr:>3}")
        print(f"    prisma[{pe.get('config','')}]: {pplan}")
        print(f"    galley[{ge.get('config','')}]: {gplan}")
    print("-" * 100)
    print(f"matched: same-tree={n_same}  different={n_diff}  prisma-only(no galley)={n_unmatched}")
    print("('tr' = transpositions Galley inserts; prisma emits none. same-tree ignores "
          "transposes & formats, comparing only which operands each contraction groups.)")


def _contraction_groups(entry):
    """For each contraction node, the SET of input-operand labels in its subtree —
    a transpose-agnostic fingerprint of the contraction tree."""
    ops = entry["operands"]
    ni = len(ops)
    nodes = entry["nodes"]

    def inputs(pos):
        if pos < ni:
            return frozenset([pos])
        s = set()
        for r in nodes[pos - ni]["operands"]:
            s |= inputs(r)
        return frozenset(s)

    groups = []
    for k, nd in enumerate(nodes):
        if nd.get("contract") is None:
            continue
        groups.append(inputs(ni + k))
    return sorted(groups, key=lambda s: (len(s), sorted(s)))


def _same_tree(a, b):
    try:
        return _contraction_groups(a) == _contraction_groups(b)
    except Exception:
        return False


if __name__ == "__main__":
    main()
