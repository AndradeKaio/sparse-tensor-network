import argparse

import pandas as pd
import plotly.graph_objects as go


BOX = dict(showline=True, linewidth=1.2, linecolor="#444", mirror=True)


def plot_ablation(
    ablation_results, output="ablation", show=True, show_title: bool = False
):
    CONFIGS = ["model", "parallel", "fusion", "blas"]

    PALETTE = {
        "model": "#E69F00",
        "parallel": "#0072B2",
        "fusion": "#56B4E9",
        "blas": "#009E73",
    }

    LABEL = {
        "model": "cost-model",
        "parallel": "parallel",
        "fusion": "fusion",
        "blas": "BLAS",
    }

    df = pd.read_csv(ablation_results)
    for c in CONFIGS:
        df[c] = pd.to_numeric(df[c], errors="coerce")

    fig = go.Figure()
    for c in CONFIGS:
        fig.add_trace(
            go.Bar(
                x=df["expression"],
                y=df[c],
                name=LABEL[c],
                marker_color=PALETTE[c],
                marker_line=dict(color="white", width=0.6),
                hovertemplate="%{x}<br>" + LABEL[c] + " %{y:.3f} ms<extra></extra>",
            )
        )

    n = df["N"].iloc[0] if len(df) else ""
    d = df["dens"].iloc[0] if len(df) else ""
    th = df["threads"].iloc[0] if len(df) else ""
    fig.update_layout(
        title=f"Ablation study N={n} . d={d} x {th} threads" if show_title else "",
        barmode="group",
        bargap=0.25,
        bargroupgap=0.08,
        template="plotly_white",
        width=1050,
        height=560,
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.01,
            xanchor="left",
            x=0.0,
            bgcolor="rgba(255,255,255,0.65)",
            bordercolor="#ccc",
            borderwidth=1,
        ),
    )
    fig.update_xaxes(title_text="expression", tickangle=-30, **BOX)
    fig.update_yaxes(title_text="compute time (ms, log)", type="log", **BOX)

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
        "--show-title",
        help="display the title of the figure",
    )
    a = ap.parse_args()
    out = a.output or a.figure

    if a.figure == "ablation":
        plot_ablation(a.input, out)


if __name__ == "__main__":
    main()
