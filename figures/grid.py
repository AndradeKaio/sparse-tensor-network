#!/usr/bin/env python3

import argparse
from pathlib import Path

import pandas as pd
import plotly.express as px

HERE = Path(__file__).resolve().parent
DEFAULT_CSV = HERE.parent / "results" / "full_sweep_04_12.csv"
EXPR_CSV = HERE.parent / "expressions.csv"

COMPILERS = [
    "prisma-lazy",
    "prisma-assemble",
    "prisma-parallel-lazy",
    "galley",
    "taco",
    "sparseauto",
]
COLORS = {
    "prisma-lazy": "#2a78d6",
    "prisma-assemble": "#eb6834",
    "prisma-parallel-lazy": "#1baf7a",
    "galley": "#eda100",
    "taco": "#e87ba4",
    "sparseauto": "#800080",
}


def _trimmean(s):
    s = s.dropna()
    if len(s) <= 2:
        return s.mean()
    return s.sort_values().iloc[1:-1].mean()


def expr_names(path=EXPR_CSV):
    e = pd.read_csv(path, header=None, names=["expression", "format", "source", "name"])
    e["ord"] = range(len(e))
    return e[["expression", "format", "name", "ord"]]


def load_csv(path=DEFAULT_CSV, metric="total", agg="mean"):
    df = pd.read_csv(path, skiprows=2)
    com = pd.to_numeric(df["compute"], errors="coerce")
    sym = pd.to_numeric(df["symbolic"], errors="coerce")
    df["ms"] = com if metric == "compute" else sym + com
    df["N"] = df["dimensions"].str.extract(r"i=(\d+)").astype(int)

    keys = ["compiler", "expression", "format", "N", "density", "threads"]
    if agg == "trim":
        g = df.groupby(keys)["ms"].apply(_trimmean).reset_index()
    else:
        g = df.groupby(keys, as_index=False)["ms"].agg(agg)

    names = expr_names()
    g = g.merge(names, on=["expression", "format"], how="left")
    g["name"] = g["name"].fillna(g["expression"] + " [" + g["format"] + "]")
    g["ord"] = g["ord"].fillna(9999)
    return g


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--csv", default=str(DEFAULT_CSV))
    ap.add_argument(
        "--metric",
        default="total",
        choices=["total", "compute"],
        help="total = assemble/symbolic + compute; compute = compute only",
    )
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument(
        "--agg",
        default="mean",
        choices=["mean", "median", "min", "trim"],
        help="how to aggregate reps (trim = drop slowest+fastest, then mean)",
    )
    ap.add_argument(
        "--shared-y",
        action="store_true",
        help="share the y-axis across the whole grid (default: per facet)",
    )
    ap.add_argument("--out", default=str(HERE / "grid"))
    args = ap.parse_args()

    df = load_csv(args.csv, args.metric, args.agg)
    sub = df[df.threads == args.threads].copy()
    sub = sub.dropna(subset=["ms"])
    if sub.empty:
        raise SystemExit(f"no data at threads={args.threads}")

    kern_order = sub.sort_values("ord")["name"].drop_duplicates().tolist()
    n_order = sorted(sub.N.unique())
    d_order = sorted(sub.density.unique())

    fig = px.bar(
        sub,
        x="name",
        y="ms",
        color="compiler",
        barmode="group",
        facet_row="N",
        facet_col="density",
        category_orders={
            "compiler": COMPILERS,
            "name": kern_order,
            "N": n_order,
            "density": d_order,
        },
        color_discrete_map=COLORS,
        log_y=True,
        labels={"ms": f"{args.metric} runtime (ms)", "name": ""},
    )
    if not args.shared_y:
        fig.update_yaxes(matches=None)
    fig.update_xaxes(tickangle=-40, tickfont=dict(size=8))
    fig.for_each_annotation(
        lambda a: a.update(text=a.text.replace("density=", "d="), font=dict(size=11))
    )
    fig.update_layout(
        title=dict(
            text=f"Einsum sweep &mdash; {args.metric} runtime "
            f"(threads={args.threads}, agg={args.agg})",
            font=dict(size=16),
        ),
        template="plotly_white",
        bargap=0.25,
        bargroupgap=0.0,
        legend=dict(
            title="", orientation="h", yanchor="bottom", y=1.015, xanchor="left", x=0
        ),
        height=300 * len(n_order) + 110,
        width=430 * len(d_order),
        margin=dict(l=60, r=20, t=100, b=100),
        font=dict(size=11),
    )

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.write_html(str(out) + ".html", include_plotlyjs="cdn")
    print("wrote", str(out) + ".html", f"({sub.name.nunique()} kernels)")
    try:
        fig.write_image(str(out) + ".svg")
        print("wrote", str(out) + ".svg")
    except (Exception, SystemExit) as e:
        print(f"error generating the svg file {str(e)}")


if __name__ == "__main__":
    main()
