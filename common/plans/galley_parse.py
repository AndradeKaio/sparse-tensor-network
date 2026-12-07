#!/usr/bin/env python3
"""Parse Galley's verbose *Physical Plan* text into the prisma plan-IR node schema
(prisma_plans_v1_all.json), making every transposition Galley inserts an EXPLICIT
node (`ij->ji`) rather than a hidden copy. prisma cannot emit transposes, so making
them first-class nodes is exactly what lets us diff a Galley plan against a prisma
plan and see where they differ.

Node schema (per prisma_plans_v1_all.json), operands are absolute tape positions
(0..ninputs-1 = inputs, then one slot per node in creation order). Every node is
uniform: {operands, out_indices, contract, fmt, levels}.
  contraction : contract = the contracted index string (e.g. "k", "" if none)
  transpose   : a single operand, no contraction -> contract = None; it is just an
                einsum with no reduction, and the reordering is read off operands[0]'s
                own indices vs this node's (permuted, unsorted) out_indices.

Galley physical-plan grammar we read (from galley_scheduler(verbose=true)):
  Query(Alias(NAME,..), Materialize(Value(fmt),Value(fmt), OUT_IDX..., INNER), LOOP...)
  INNER transpose : Aggregate(Value(InitWriter..),Value(0.0), SRC)      SRC=Input/Alias
  INNER contract  : Aggregate(Value(+),Value(0.0), CIDX..., MapJoin(Value(*), OPS...))
"""
import re

GAL_FMT = {"dense": "d", "bytemap": "b", "sparse_list": "s", "hash": "h",
           "sparse": "s", "default": "d"}


def _match_paren(s, open_idx):
    depth = 0
    for k in range(open_idx, len(s)):
        if s[k] == "(":
            depth += 1
        elif s[k] == ")":
            depth -= 1
            if depth == 0:
                return k
    return -1


def _args(s):
    """Top-level comma split (parens balanced)."""
    out, d, last = [], 0, 0
    for k, ch in enumerate(s):
        if ch == "(":
            d += 1
        elif ch == ")":
            d -= 1
        elif ch == "," and d == 0:
            out.append(s[last:k])
            last = k + 1
    out.append(s[last:])
    return out


def _resolve(op, opmap, alias2pos):
    """An operand reference -> (tape position, its index order as used). Base inputs
    are matched by their ORDERED index string first (so two operands with the same
    index set but different order, e.g. jk vs kj, are told apart), falling back to
    the index set when the order isn't a declared operand."""
    op = op.strip()
    m = re.match(r"Input\(([^)]*)\)", op)
    if m:
        order = "".join(t.split("::")[0].strip() for t in m.group(1).split(","))
        pos = opmap.get(order, opmap.get(frozenset(order)))
        return pos, order
    a = re.match(r"Alias\(([^,)]+)", op)
    name = a.group(1).strip()
    order = "".join(re.findall(r"([a-z])::", op))
    return alias2pos[name], order


def _finalize(nodes, ninputs, operands, output):
    """Derive each CONTRACTION node's out_indices/contract from the DAG (sorted,
    matching prisma). A transpose (contract is None) keeps its explicit ordered
    out_indices untouched."""
    oset = set(output)

    def subtree(pos):
        if pos < ninputs:
            return {pos}
        out = set()
        for r in nodes[pos - ninputs]["operands"]:
            out |= subtree(r)
        return out

    for k, nd in enumerate(nodes):
        if nd["contract"] is None:          # transpose: no reduction to derive
            continue
        pos = ninputs + k
        present = set()
        for r in nd["operands"]:
            present |= (set(operands[r]) if r < ninputs
                        else set(nodes[r - ninputs]["out_indices"]))
        sub = subtree(pos)
        outside = oset | set().union(
            *[set(operands[i]) for i in range(ninputs) if i not in sub], set())
        oi = present & outside
        nd["out_indices"] = "".join(sorted(oi))
        nd["contract"] = "".join(sorted(present - oi))


def parse_physical_plan(text, operands, output):
    """operands: list of per-operand index strings, e.g. ['ij','jk','kl'].
    Returns (ninputs, nodes)."""
    a = text.find("Physical Plan")
    a = text.find("\n", a)
    b = text.find("---", a + 1)
    block = text[a:b if b > 0 else len(text)]

    opmap = {}                       # ordered string first, index set as fallback
    for i, op in enumerate(operands):
        opmap[op] = i
        opmap.setdefault(frozenset(op), i)
    ninputs = len(operands)
    alias2pos, nodes, i = {}, [], 0
    while True:
        q = block.find("Query(", i)
        if q < 0:
            break
        popen = block.find("(", q)
        qe = _match_paren(block, popen)
        i = qe + 1
        inner = block[popen + 1:qe]

        nm = re.match(r"\s*Alias\(([^,)]+)", inner) or re.match(r"\s*([^,\n]+)", inner)
        name = nm.group(1).strip()

        mi = inner.find("Materialize(")
        if mi < 0:
            continue
        mo = inner.find("(", mi)
        mat = inner[mo + 1:_match_paren(inner, mo)]
        fmts, out_idx, expr = [], [], None
        for arg in _args(mat):
            arg = arg.strip()
            fm = re.fullmatch(r"Value\(t_(\w+)\)", arg)
            if fm and expr is None and not out_idx:
                fmts.append(fm.group(1))
            elif re.fullmatch(r"[a-z]", arg) and expr is None:
                out_idx.append(arg)
            elif expr is None:
                expr = arg
        fmt = "".join(GAL_FMT.get(f, f[0]) for f in fmts)
        out_order = "".join(out_idx)

        ago = expr.find("(")
        agargs = _args(expr[ago + 1:_match_paren(expr, ago)])
        if "InitWriter" in expr:                       # ---- transpose ----
            # a reindex: one operand, no reduction. contract=None marks it; the
            # permutation is operands[0]'s indices -> this node's (unsorted) out_indices.
            ref, _ = _resolve(agargs[-1], opmap, alias2pos)
            nodes.append(dict(operands=[ref], out_indices=out_order, contract=None,
                              fmt=(fmt[0] if fmt else None), levels=fmt))
        else:                                          # ---- contraction ----
            mj = next(x for x in agargs if x.strip().startswith("MapJoin"))
            mjo = mj.find("(")
            refs = [_resolve(op, opmap, alias2pos)[0]
                    for op in _args(mj[mjo + 1:_match_paren(mj, mjo)])[1:]]
            # out_indices/contract derived from the DAG in _finalize
            nodes.append(dict(operands=refs, out_indices="", contract="",
                              fmt=(fmt[0] if fmt else None), levels=fmt))
        alias2pos[name] = ninputs + len(nodes) - 1

    _finalize(nodes, ninputs, operands, output)
    return ninputs, nodes


def render(nodes, ninputs, operands, names="ABCDEFG"):
    """Expr-tree string; a transpose (contract is None) shows as X[ij->ji], its
    source indices read off operands/prior-node out_indices."""
    def idx_of(pos):
        return operands[pos] if pos < ninputs else nodes[pos - ninputs]["out_indices"]

    def r(pos):
        if pos < ninputs:
            return names[pos] if pos < len(names) else f"#{pos}"
        nd = nodes[pos - ninputs]
        if nd["contract"] is None:                 # transpose
            src = nd["operands"][0]
            return f"{r(src)}[{idx_of(src)}->{nd['out_indices']}]"
        return "(" + "*".join(r(o) for o in nd["operands"]) + ")" + (nd["levels"] or "[]")
    return r(ninputs + len(nodes) - 1) if nodes else ""


if __name__ == "__main__":  # self-test on the captured plans
    import json
    for f, ops, out in [("/tmp/gv_sddmm.txt", ["ij", "ik", "jk", "jl", "lm"], "im"),
                        ("/tmp/gv_ttmc.txt", ["ikl", "lj", "kj", "jm"], "im")]:
        ni, nds = parse_physical_plan(open(f).read(), ops, out)
        print(f"\n== {f}  operands={ops} ->{out} ==")
        print("plan:", render(nds, ni, ops))
        for k, nd in enumerate(nds):
            print(f"  [{ni+k}] {json.dumps(nd)}")
