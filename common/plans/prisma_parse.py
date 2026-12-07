#!/usr/bin/env python3
"""Parse prisma's plan `summary` string (expr_render) into the prisma plan-IR node
schema used by galley_plans_v1_all.json, so prisma and galley plans are directly
comparable. The summary e.g. `((A*B*C)ds*D)dd` encodes the whole tree: leaves are
operand letters A,B,... and each `(...)levels` is a node whose per-level output
format is the trailing d/s run (`[]` = scalar). Node tape positions are assigned in
post-order (children before parents); out_indices/contract are derived from the DAG
by the same survival rule as galley (reusing galley_parse._finalize)."""
import os, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from galley_parse import _finalize

NAMES = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz"


def parse_summary(summary, operands, output):
    """summary: prisma's expr_render; operands: list of index strings. -> (ninputs, nodes)."""
    ninputs = len(operands)
    nodes = []
    s = summary

    def parse(i):
        if s[i] == "(":                       # a contraction node
            i += 1
            children = []
            while s[i] != ")":
                child, i = parse(i)
                children.append(child)
                if i < len(s) and s[i] == "*":
                    i += 1
            i += 1                              # consume ')'
            if s[i:i + 2] == "[]":              # scalar output: no levels
                levels = ""
                i += 2
            else:
                j = i
                while j < len(s) and s[j] in "dsb":
                    j += 1
                levels, i = s[i:j], j
            nodes.append(dict(operands=children, out_indices="", contract="",
                              fmt=(levels[0] if levels else None), levels=levels))
            return ninputs + len(nodes) - 1, i
        # a leaf operand letter
        return NAMES.index(s[i]), i + 1

    if summary:
        parse(0)
    _finalize(nodes, ninputs, operands, output)   # fills out_indices/contract from the DAG
    return ninputs, nodes


if __name__ == "__main__":  # quick self-test
    import json
    for summ, ops, out in [("((A*B)dd*C)dd", ["ij", "jk", "kl"], "il"),
                           ("((A*(B*C)d)ds*D)ds", ["ij", "jk", "kj", "jl"], "il"),
                           ("(A*B*C)[]", ["ij", "jk", "ki"], "")]:
        ni, nds = parse_summary(summ, ops, out)
        print(summ, "->")
        for k, nd in enumerate(nds):
            print(f"  [{ni+k}] {json.dumps(nd)}")
