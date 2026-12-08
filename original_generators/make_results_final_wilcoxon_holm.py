#!/usr/bin/env python3
from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.lines import Line2D

try:
    from scipy.stats import wilcoxon
except Exception as e:
    raise RuntimeError("This script needs scipy. Install it with: pip install scipy") from e


ROOT = Path(".")
RESULTS = ROOT / "Results_Final"
TAB_IN = RESULTS / "Tables"
TAB_OUT = RESULTS / "Tables" / "statistics"
FIG_OUT = RESULTS / "Figures" / "statistics"
TAB_OUT.mkdir(parents=True, exist_ok=True)
FIG_OUT.mkdir(parents=True, exist_ok=True)

FONT_SIZE = 11
MANUSCRIPT_WIDTH = 6.75
SINGLE_PANEL_HEIGHT = 3.10

mpl.rcParams.update({
    "font.family": "serif",
    "font.serif": ["DejaVu Serif", "Times New Roman", "Times"],
    "mathtext.fontset": "dejavuserif",
    "font.size": FONT_SIZE,
    "axes.labelsize": FONT_SIZE,
    "axes.titlesize": FONT_SIZE,
    "xtick.labelsize": FONT_SIZE,
    "ytick.labelsize": FONT_SIZE,
    "legend.fontsize": FONT_SIZE - 1,
    "axes.linewidth": 0.75,
    "xtick.major.width": 0.75,
    "ytick.major.width": 0.75,
    "xtick.major.size": 3.0,
    "ytick.major.size": 3.0,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "savefig.format": "pdf",
    "savefig.dpi": 300,
})

METRICS = ["RMSE", "MAE", "NRMSE_percent", "NMAE_percent", "R2"]

GROUPS = {
    "ablation": {
        "csv": TAB_IN / "ablation_all_horizon.csv",
        "reference": "A6 PRX-Net",
        "caption": "Wilcoxon signed-rank test with Holm correction for ablation variants against A6 PRX-Net.",
        "label": "tab_ablation_wilcoxon_holm",
        "figure_title": "Ablation significance against A6 PRX-Net",
    },
    "sota": {
        "csv": TAB_IN / "sota_all_horizon.csv",
        "reference": "PRX-Net",
        "caption": "Wilcoxon signed-rank test with Holm correction for representative baselines against PRX-Net.",
        "label": "tab_sota_wilcoxon_holm",
        "figure_title": "Baseline significance against PRX-Net",
    },
}

MODEL_COLOR = {
    "A1 edRVFL": "#0072B2",
    "A2 edRVFL-SF": "#56B4E9",
    "A3 PRR-edRVFL": "#009E73",
    "A4 PRRBM": "#E69F00",
    "A5 PRRBM-RRCM": "#CC79A7",
    "A6 PRX-Net": "#D55E00",
    "edRVFL": "#0072B2",
    "LSTM": "#E69F00",
    "TCN": "#009E73",
    "iTransformer": "#CC79A7",
    "PatchTST": "#56B4E9",
    "PRX-Net": "#D55E00",
}

MODEL_HATCH = {
    "A1 edRVFL": "",
    "A2 edRVFL-SF": "//",
    "A3 PRR-edRVFL": "..",
    "A4 PRRBM": "xx",
    "A5 PRRBM-RRCM": "\\\\",
    "edRVFL": "",
    "LSTM": "//",
    "TCN": "..",
    "iTransformer": "xx",
    "PatchTST": "\\\\",
}

MODEL_SHORT = {
    "A1 edRVFL": "A1",
    "A2 edRVFL-SF": "A2",
    "A3 PRR-edRVFL": "A3",
    "A4 PRRBM": "A4",
    "A5 PRRBM-RRCM": "A5",
    "edRVFL": "edRVFL",
    "LSTM": "LSTM",
    "TCN": "TCN",
    "iTransformer": "iTrans.",
    "PatchTST": "PatchTST",
}


def darken(hex_color: str, factor: float = 0.70) -> str:
    hex_color = hex_color.lstrip("#")
    r = int(hex_color[0:2], 16)
    g = int(hex_color[2:4], 16)
    b = int(hex_color[4:6], 16)
    r = max(0, min(255, int(r * factor)))
    g = max(0, min(255, int(g * factor)))
    b = max(0, min(255, int(b * factor)))
    return f"#{r:02X}{g:02X}{b:02X}"


def get_style(model: str) -> dict:
    color = MODEL_COLOR.get(model, "#4E79A7")
    return {
        "facecolor": color,
        "edgecolor": darken(color, 0.60),
        "hatch": MODEL_HATCH.get(model, ""),
    }


def holm_adjust(pvals: np.ndarray) -> np.ndarray:
    pvals = np.asarray(pvals, dtype=float)
    m = len(pvals)
    order = np.argsort(pvals)
    adjusted = np.empty(m)
    running = 0.0

    for rank, idx in enumerate(order):
        val = (m - rank) * pvals[idx]
        running = max(running, val)
        adjusted[idx] = min(1.0, running)

    return adjusted


def safe_wilcoxon(diff: np.ndarray) -> float:
    diff = np.asarray(diff, dtype=float)
    diff = diff[np.isfinite(diff)]
    diff = diff[diff != 0]

    if len(diff) == 0:
        return 1.0

    return float(wilcoxon(diff, zero_method="wilcox", alternative="two-sided").pvalue)


def compute_group_significance(df: pd.DataFrame, reference: str) -> pd.DataFrame:
    ref = df[df["Model"] == reference][
        ["Dataset", "Horizon", "RMSE", "MAE", "NRMSE_percent", "NMAE_percent", "R2"]
    ].copy()

    ref = ref.rename(columns={m: f"{m}_ref" for m in METRICS})

    rows = []
    compared_models = [m for m in df["Model"].unique() if m != reference]

    for model in sorted(compared_models):
        cur = df[df["Model"] == model].copy()
        merged = cur.merge(ref, on=["Dataset", "Horizon"], how="inner")

        if merged.empty:
            continue

        row = {"Model": model, "Pairs": int(len(merged))}

        for metric in METRICS:
            diff = merged[metric].to_numpy(float) - merged[f"{metric}_ref"].to_numpy(float)
            row[f"Mean_{metric}_diff"] = float(np.mean(diff))
            row[f"p_{metric}"] = safe_wilcoxon(diff)

        rows.append(row)

    out = pd.DataFrame(rows)

    for metric in METRICS:
        out[f"p_Holm_{metric}"] = holm_adjust(out[f"p_{metric}"].to_numpy(float))

    return out


def fmt_float(x: float, nd: int = 4) -> str:
    try:
        x = float(x)
    except Exception:
        return "--"

    if not np.isfinite(x):
        return "--"

    if 0 < abs(x) < 0.0001:
        return f"{x:.2e}"

    return f"{x:.{nd}f}"


def latex_escape(x: object) -> str:
    return str(x).replace("_", r"\_").replace("%", r"\%").replace("&", r"\&")


def write_significance_table(sig: pd.DataFrame, out_tex: Path, caption: str, label: str) -> None:
    with open(out_tex, "w") as f:
        f.write("\\begin{table}[h!]\n")
        f.write("\\centering\n")
        f.write(f"\\caption{{{caption}}}\n")
        f.write(f"\\label{{{label}}}\n")
        f.write("\\scriptsize\n")
        f.write("\\setlength{\\tabcolsep}{3.0pt}\n")
        f.write("\\renewcommand{\\arraystretch}{1.08}\n")
        f.write("\\resizebox{\\textwidth}{!}{%\n")
        f.write("\\begin{tabular}{lrrrrrr}\n")
        f.write("\\toprule\n")
        f.write("Model & Pairs & $\\Delta$RMSE & $p_{\\mathrm{Holm}}$ RMSE & $\\Delta$MAE & $p_{\\mathrm{Holm}}$ MAE & $p_{\\mathrm{Holm}}$ $R^2$ \\\\\n")
        f.write("\\midrule\n")

        for _, r in sig.iterrows():
            cells = [
                latex_escape(r["Model"]),
                str(int(r["Pairs"])),
                fmt_float(r["Mean_RMSE_diff"], 2),
                fmt_float(r["p_Holm_RMSE"], 4),
                fmt_float(r["Mean_MAE_diff"], 2),
                fmt_float(r["p_Holm_MAE"], 4),
                fmt_float(r["p_Holm_R2"], 4),
            ]
            f.write(" & ".join(cells) + " \\\\\n")

        f.write("\\bottomrule\n")
        f.write("\\end{tabular}%\n")
        f.write("}\n")
        f.write("\\end{table}\n")


def make_legend_handles(models: list[str]) -> tuple[list, list[str]]:
    handles = []
    labels = []

    for model in models:
        style = get_style(model)
        handles.append(
            Patch(
                facecolor=style["facecolor"],
                edgecolor=style["edgecolor"],
                hatch=style["hatch"],
                linewidth=0.70,
            )
        )
        labels.append(MODEL_SHORT.get(model, model))

    # Add significance threshold to the same legend.
    handles.append(
        Line2D(
            [0],
            [0],
            color="#D55E00",
            linestyle="--",
            linewidth=1.05,
        )
    )
    labels.append(r"$\alpha=0.05$")

    return handles, labels


def plot_significance(sig: pd.DataFrame, out_pdf: Path, title: str) -> None:
    sig = sig.sort_values("p_Holm_RMSE", ascending=True).copy()
    vals = -np.log10(np.clip(sig["p_Holm_RMSE"].to_numpy(float), 1e-300, 1.0))
    models = sig["Model"].tolist()
    x = np.arange(len(sig))
    threshold = -np.log10(0.05)

    fig, ax = plt.subplots(figsize=(MANUSCRIPT_WIDTH, SINGLE_PANEL_HEIGHT))
    fig.subplots_adjust(left=0.090, right=0.985, bottom=0.155, top=0.805)

    for i, model in enumerate(models):
        style = get_style(model)
        ax.bar(
            x[i],
            vals[i],
            width=0.62,
            facecolor=style["facecolor"],
            edgecolor=style["edgecolor"],
            hatch=style["hatch"],
            linewidth=0.70,
            alpha=0.96,
        )

    ax.axhline(threshold, color="#D55E00", linestyle="--", linewidth=1.05)

    ax.set_xticks(x)
    ax.set_xticklabels([""] * len(x))
    ax.tick_params(axis="x", length=0)
    ax.set_xlabel("Compared models")
    ax.set_ylabel(r"$-\log_{10}(p_{\mathrm{Holm}})$")
    ax.grid(True, axis="y", linestyle="--", linewidth=0.42, color="#D8E7F3")
    ax.set_axisbelow(True)

    ymax = max(float(vals.max()) * 1.18, threshold * 1.35, 1.0)
    ax.set_ylim(0, ymax)
    ax.set_xlim(-0.55, len(sig) - 0.45)

    for spine in ax.spines.values():
        spine.set_linewidth(0.75)
        spine.set_color("#334E68")

    handles, labels = make_legend_handles(models)
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.965),
        ncol=min(6, len(labels)),
        frameon=False,
        columnspacing=0.85,
        handlelength=1.45,
        handletextpad=0.35,
        borderaxespad=0.0,
    )

    fig.savefig(out_pdf)
    plt.close(fig)


def main() -> None:
    for group, cfg in GROUPS.items():
        csv_path = cfg["csv"]

        if not csv_path.exists():
            print(f"[MISS] {csv_path}")
            continue

        df = pd.read_csv(csv_path)
        sig = compute_group_significance(df, cfg["reference"])

        out_csv = TAB_OUT / f"{group}_wilcoxon_holm.csv"
        out_tex = TAB_OUT / f"{group}_wilcoxon_holm.tex"
        out_pdf = FIG_OUT / f"{group}_wilcoxon_holm_rmse.pdf"

        sig.to_csv(out_csv, index=False)
        write_significance_table(sig, out_tex, cfg["caption"], cfg["label"])
        plot_significance(sig, out_pdf, cfg["figure_title"])

        print(f"[WRITE] {out_csv}")
        print(f"[WRITE] {out_tex}")
        print(f"[WRITE] {out_pdf}")

        print(f"\n[{group.upper()} SIGNIFICANCE]")
        show_cols = [
            "Model", "Pairs", "Mean_RMSE_diff", "p_Holm_RMSE",
            "Mean_MAE_diff", "p_Holm_MAE", "p_Holm_R2",
        ]
        print(sig[show_cols].to_string(index=False))

    print("\nDone. Regenerated colored significance tables and figures.")
    print("The alpha threshold is now shown in the legend, not inside the plot.")


if __name__ == "__main__":
    main()
