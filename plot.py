import argparse

import pandas as pd
import plotly.graph_objects as go


BOX = dict(showline=True, linewidth=1.2, linecolor="#444", mirror=True)


def plot_ablation(
    ablation_results,
    output="ablation",
    show=True,
    show_title: bool = False,
    baseline: str = "galley",
):
    LEVELS = [
        ("model", "prisma", "#E69F00"),
        ("parallel", "parallel", "#0072B2"),
        ("fusion,parallel", "parallel+fusion", "#56B4E9"),
        ("blas,parallel", "parallel+blas", "#009E73"),
    ]
    SERIAL_LEVELS = set()

    df = pd.read_csv(ablation_results)
    df = df[df["status"] == "ok"].copy()
    df["total"] = pd.to_numeric(df["compute"], errors="coerce")
    df["threads"] = pd.to_numeric(df["threads"], errors="coerce")
    pr = df[df["compiler"] == "prisma"]
    piv = pr.pivot_table(index="name", columns="opt", values="total", aggfunc="mean")

    levels = [l for l in LEVELS if l[0] in piv.columns]
    opts = [o for o, _, _ in levels]

    if baseline in ("galley", "taco", "sparseauto"):
        b = df[df["compiler"] == baseline]
        ref_par = b[b["threads"] == b["threads"].max()].groupby("name")["total"].mean()
        ref_ser = b[b["threads"] == b["threads"].min()].groupby("name")["total"].mean()
        if ref_par.empty:
            print(f"[plot] no {baseline} rows; using cost-model as baseline")
            baseline, ref_par, ref_ser = "model", piv[opts[0]], piv[opts[0]]
    else:
        ref_par = ref_ser = piv["model"] if "model" in piv.columns else piv[opts[0]]

    def ref_for(opt):
        return ref_ser if opt in SERIAL_LEVELS else ref_par

    names = [
        n
        for n in piv.index
        if piv.loc[n, opts].notna().all()
        and all(n in ref_for(o).index and ref_for(o)[n] > 0 for o in opts)
    ]
    piv = piv.loc[names]
    ref_label = {
        "galley": "Galley",
        "taco": "TACO",
        "sparseauto": "SparseAuto",
        "model": "cost-model",
    }.get(baseline, baseline)

    fig = go.Figure()
    for o, lbl, color in levels:
        base = ref_for(o).reindex(names)  # thread-matched SparseAuto reference
        step = base / piv[o]  # speedup of this stage over its matched baseline
        fig.add_trace(
            go.Bar(
                x=names,
                y=step,
                name=lbl,
                marker_color=color,  # keep the pass colour across expressions
                marker_line=dict(color="white", width=0.6),
                text=[f"{s:.2f}×" for s in step],
                textposition="outside",
                textfont=dict(size=10),
                hovertemplate="%{x}<br>"
                + lbl
                + ": %{y:.2f}× over "
                + ref_label
                + "<extra></extra>",
            )
        )

    n = pr["N"].iloc[0] if "N" in pr and len(pr) else ""
    d = pr["density"].iloc[0] if "density" in pr and len(pr) else ""
    th = pr["threads"].iloc[0] if "threads" in pr and len(pr) else ""
    fig.update_layout(
        title=(
            f"Optimization ablation · per-stage speedup · N={n} · d={d} · {th} threads"
            if show_title
            else ""
        ),
        barmode="group",
        bargap=0.25,
        bargroupgap=0.06,
        template="plotly_white",
        width=1050,
        height=560,
        legend=dict(
            orientation="h",
            yanchor="top",
            y=0.98,
            xanchor="center",
            x=0.5,
            bgcolor="rgba(255,255,255,0.8)",
            bordercolor="#ccc",
            borderwidth=1,
        ),
    )
    fig.add_hline(y=1.0, line=dict(color="black", width=1, dash="dash"))
    fig.update_xaxes(title_text="Expression", title_standoff=6, tickangle=-30, **BOX)
    fig.update_yaxes(
        title_text=f"speedup over {ref_label} (16 threads, ×, log)",
        type="log",
        **BOX,
    )

    # a pass regresses when it makes prisma slower than the previous config
    reg = [
        f"{nm}:{lbl}"
        for (o, lbl, _), prevopt in zip(levels[1:], opts[:-1])
        for nm in names
        if (piv[prevopt] / piv[o])[nm] < 1
    ]
    if reg:
        print("[regressions: " + ", ".join(reg) + "]")

    html = f"{output}.html"
    fig.write_html(html)
    if show:
        fig.show()
    try:
        fig.write_image(f"{output}.svg")
    except Exception as e:
        print(f"[svg skipped: {e} — `pip install kaleido` to enable]")
    print(f"-> {html}")


def main():
    ap = argparse.ArgumentParser(description="plot figures from the prisma benchmark")
    ap.add_argument("--figure", choices=["ablation", "sweep", "mem"], required=True)
    ap.add_argument("--input", required=True, help="benchmark results csv")
    ap.add_argument(
        "--output",
        help="the name of the output figure (default is the name of the benchmark plus extensions)",
    )
    ap.add_argument(
        "--show-title", action="store_true", help="display the figure title"
    )
    ap.add_argument(
        "--baseline",
        default="galley",
        help="ablation speedup reference: galley | taco | sparseauto | model (cost-model)",
    )
    a = ap.parse_args()
    out = a.output or a.figure

    if a.figure == "ablation":
        plot_ablation(a.input, out, show_title=a.show_title, baseline=a.baseline)


if __name__ == "__main__":
    main()
