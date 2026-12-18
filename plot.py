import argparse

import pandas as pd
import plotly.graph_objects as go


BOX = dict(showline=True, linewidth=1.2, linecolor="#444", mirror=True)


def plot_ablation(
    ablation_results,
    output="ablation",
    show=True,
    title: str = None,
    baseline: str = "sparseauto",
    warmup: int = 5,
    aggregation: str = "mean",
):
    LEVELS = [
        ("model", "Prisma", "#E69F00"),
        ("parallel", "+Parallel", "#0072B2"),
        ("fusion,parallel", "+Parallel+Fusion", "#56B4E9"),
        ("blas,parallel", "+Parallel+BLAS", "#009E73"),
    ]
    SERIAL_LEVELS = set()

    df = pd.read_csv(ablation_results)
    df = df[df["status"] == "ok"].copy()
    df["run"] = pd.to_numeric(df["run"], errors="coerce")
    df = df[df["run"] >= warmup]
    df["total"] = pd.to_numeric(df["compute"], errors="coerce")
    df["threads"] = pd.to_numeric(df["threads"], errors="coerce")
    pr = df[df["compiler"] == "prisma"]
    piv = pr.pivot_table(
        index="name", columns="opt", values="total", aggfunc=aggregation
    )

    levels = [l for l in LEVELS if l[0] in piv.columns]
    opts = [o for o, _, _ in levels]

    if baseline in ("galley", "taco", "sparseauto"):
        b = df[df["compiler"] == baseline]
        ref_par = (
            b[b["threads"] == b["threads"].max()]
            .groupby("name")["total"]
            .agg(aggregation)
        )
        ref_ser = (
            b[b["threads"] == b["threads"].min()]
            .groupby("name")["total"]
            .agg(aggregation)
        )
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
        "sparseauto": "SparseAuto",
        "model": "cost-model",
    }.get(baseline, baseline)

    # speedup of each config, and the winning (highest) config per expression
    steps = {o: ref_for(o).reindex(names) / piv[o] for o, _, _ in levels}
    best_opt = {n: max(opts, key=lambda o: steps[o][n]) for n in names}

    fig = go.Figure()
    for o, lbl, color in levels:
        step = steps[o]
        # annotate only the highest bar in each expression group
        text = [f"{step[n]:.2f}×" if best_opt[n] == o else "" for n in names]
        fig.add_trace(
            go.Bar(
                x=names,
                y=step,
                name=lbl,
                marker_color=color,
                marker_line=dict(color="white", width=0.6),
                text=text,
                textposition="outside",
                textfont=dict(size=11),
                hovertemplate="%{x}<br>"
                + lbl
                + ": %{y:.2f}× over "
                + ref_label
                + "<extra></extra>",
            )
        )

    fig.update_layout(
        title=title if title else "",
        barmode="group",
        bargap=0.25,
        bargroupgap=0.06,
        uniformtext_minsize=11,
        uniformtext_mode="show",
        template="plotly_white",
        width=1050,
        height=560,
        legend=dict(
            orientation="v",  # stacked: one entry below the other, in a box
            yanchor="top",
            y=0.98,
            xanchor="left",
            x=0.05,
            bgcolor="rgba(255,255,255,0.85)",
            bordercolor="#ccc",
            borderwidth=1,
            font=dict(size=14),
        ),
    )
    fig.add_hline(y=1.0, line=dict(color="black", width=1, dash="dash"))
    fig.update_xaxes(title_text=None, tickangle=-30, tickfont=dict(size=14), **BOX)
    fig.update_yaxes(
        title=dict(
            text=f"speedup over {ref_label} (16 threads, ×, log)",
            font=dict(size=14),
        ),
        type="log",
        **BOX,
    )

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


def plot_blas(blas_results, output="blas", title=None, warmup=5, aggregation="mean"):
    df = pd.read_csv(blas_results)
    df = df[df["status"] == "ok"].copy()
    df["run"] = pd.to_numeric(df["run"], errors="coerce")
    df = df[df["run"] >= warmup]
    for c in ("compute", "density", "threads", "N"):
        df[c] = pd.to_numeric(df[c], errors="coerce")
    xcol = "N"
    agg = (
        df.groupby(["config", "threads", xcol])["compute"]
        .agg(aggregation)
        .reset_index()
    )
    xcat = [f"{v:g}" for v in sorted(agg[xcol].dropna().unique())]
    agg["xc"] = agg[xcol].map(lambda v: f"{v:g}")

    COLORS = {"fusion": "#0072B2", "blas": "#009E73", "sparseauto": "#800080"}
    NAMES = {"sparseauto": "SparseAuto", "fusion": "Fusion", "blas": "BLAS"}
    PATTERNS = ["", "/", "x", ".", "\\", "+"]
    thread_list = sorted(agg["threads"].dropna().unique())
    pat = {th: PATTERNS[i % len(PATTERNS)] for i, th in enumerate(thread_list)}

    fig = go.Figure()
    for cfg in ("sparseauto", "fusion", "blas"):
        for th in thread_list:
            sub = agg[(agg["config"] == cfg) & (agg["threads"] == th)]
            if sub.empty:
                continue
            sub = sub.set_index("xc").reindex(xcat).reset_index()
            nm = NAMES.get(cfg, cfg)
            lbl = f"{nm} · {int(th)}t" if len(thread_list) > 1 else nm
            fig.add_trace(
                go.Bar(
                    x=sub["xc"],
                    y=sub["compute"],
                    name=lbl,
                    marker_color=COLORS[cfg],
                    marker_line=dict(color="white", width=0.6),
                    marker_pattern_shape=pat[th] if len(thread_list) > 1 else "",
                    hovertemplate=f"{xcol}=%{{x}}<br>{lbl}: %{{y:.2f}} ms<extra></extra>",
                )
            )
    fig.update_layout(
        title=title if title else "",
        barmode="group",
        bargap=0.25,
        bargroupgap=0.06,
        template="plotly_white",
        width=900,
        height=520,
        margin=dict(l=70, r=20, t=30, b=10),
        legend=dict(
            orientation="v",
            xanchor="left",
            x=0.02,
            yanchor="top",
            y=0.98,
            bgcolor="rgba(255,255,255,0.85)",
            bordercolor="#ccc",
            borderwidth=1,
            font=dict(size=13),
        ),
    )
    fig.update_xaxes(
        title_text=None,
        type="category",
        categoryorder="array",
        categoryarray=xcat,
        **BOX,
    )
    fig.update_yaxes(title_text=f"compute (ms, {aggregation}, log)", type="log", **BOX)
    html = f"{output}.html"
    fig.write_html(html)
    try:
        fig.show()
        fig.write_image(f"{output}.svg")
    except Exception as e:
        print(f"[svg skipped: {e} — `pip install kaleido` to enable]")
    print(f"-> {html}")


def main():
    ap = argparse.ArgumentParser(description="plot figures from the prisma benchmark")
    ap.add_argument(
        "--warmup", default=5, help="discard --warmup first runs of a benchmark"
    )
    ap.add_argument(
        "--figure", choices=["ablation", "sweep", "mem", "blas"], required=True
    )
    ap.add_argument("--input", required=True, help="benchmark results csv")
    ap.add_argument(
        "--output",
        help="the name of the output figure (default is the name of the benchmark plus extensions)",
    )
    ap.add_argument(
        "--title", default=None, help="custom figure title (omit for no title)"
    )
    ap.add_argument(
        "--baseline",
        default="sparseauto",
        help="using sparseauto as the baseline",
    )
    ap.add_argument(
        "--aggregation",
        choices=["mean", "median", "min"],
        default="mean",
        help="how to aggregate the kept reps of each config",
    )
    a = ap.parse_args()
    out = a.output or a.figure

    if a.figure == "ablation":
        plot_ablation(
            a.input,
            out,
            title=a.title,
            baseline=a.baseline,
            warmup=int(a.warmup),
            aggregation=a.aggregation,
        )
    elif a.figure == "blas":
        plot_blas(
            a.input,
            out,
            title=a.title,
            warmup=int(a.warmup),
            aggregation=a.aggregation,
        )


if __name__ == "__main__":
    main()
