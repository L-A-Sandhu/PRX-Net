#!/usr/bin/env python3
from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

ROOT = Path(".")
RESULTS = ROOT / "Results_Final"

TAB_IN = RESULTS / "Tables"
FIG_ABL = RESULTS / "Figures" / "ablation"
FIG_SOTA = RESULTS / "Figures" / "sota"
FIG_ABL.mkdir(parents=True, exist_ok=True)
FIG_SOTA.mkdir(parents=True, exist_ok=True)

FONT_SIZE = 11
MANUSCRIPT_WIDTH = 6.75
THREE_PANEL_HEIGHT = 2.95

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

MODEL_MARKER = {
    "A1 edRVFL": "o",
    "A2 edRVFL-SF": "s",
    "A3 PRR-edRVFL": "^",
    "A4 PRRBM": "D",
    "A5 PRRBM-RRCM": "P",
    "A6 PRX-Net": "*",
    "edRVFL": "o",
    "LSTM": "s",
    "TCN": "^",
    "iTransformer": "D",
    "PatchTST": "P",
    "PRX-Net": "*",
}

MODEL_LINESTYLE = {
    "A1 edRVFL": "-",
    "A2 edRVFL-SF": "--",
    "A3 PRR-edRVFL": "-.",
    "A4 PRRBM": ":",
    "A5 PRRBM-RRCM": "-",
    "A6 PRX-Net": "-",
    "edRVFL": "-",
    "LSTM": "--",
    "TCN": "-.",
    "iTransformer": ":",
    "PatchTST": "-",
    "PRX-Net": "-",
}

MODEL_LABEL = {
    "A1 edRVFL": "A1 edRVFL",
    "A2 edRVFL-SF": "A2 edRVFL-SF",
    "A3 PRR-edRVFL": "A3 PRR-edRVFL",
    "A4 PRRBM": "A4 PRRBM",
    "A5 PRRBM-RRCM": "A5 PRRBM-RRCM",
    "A6 PRX-Net": "A6 PRX-Net",
    "edRVFL": "edRVFL",
    "LSTM": "LSTM",
    "TCN": "TCN",
    "iTransformer": "iTransformer",
    "PatchTST": "PatchTST",
    "PRX-Net": "PRX-Net",
}

DATASET_CODES = ["TEN", "CENT", "SE"]
DATASET_TO_REGION = {
    "TEN": "Tennessee",
    "CENT": "Central",
    "SE": "Southeast",
}

METRIC_PANELS = [
    ("NRMSE_percent", "NRMSE (%)"),
    ("NMAE_percent", "NMAE (%)"),
    ("R2", r"$R^2$"),
]


def normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    if "model" in df.columns and "Model" not in df.columns:
        df = df.rename(columns={"model": "Model"})
    if "dataset" in df.columns and "Dataset" not in df.columns:
        df = df.rename(columns={"dataset": "Dataset"})
    if "horizon" in df.columns and "Horizon" not in df.columns:
        df = df.rename(columns={"horizon": "Horizon"})
    if "NRMSE" in df.columns and "NRMSE_percent" not in df.columns:
        df = df.rename(columns={"NRMSE": "NRMSE_percent"})
    if "NMAE" in df.columns and "NMAE_percent" not in df.columns:
        df = df.rename(columns={"NMAE": "NMAE_percent"})

    required = ["Model", "Dataset", "Horizon", "RMSE", "MAE", "R2", "NRMSE_percent", "NMAE_percent"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise RuntimeError(f"Missing required columns: {missing}\nAvailable columns: {list(df.columns)}")

    df["Dataset"] = df["Dataset"].astype(str)
    df["Model"] = df["Model"].astype(str)
    df["Horizon"] = pd.to_numeric(df["Horizon"], errors="coerce").astype(int)

    return df


def score_models_for_top3(df: pd.DataFrame, candidate_models: list[str] | None = None) -> list[str]:
    x = df.copy()
    if candidate_models is not None:
        x = x[x["Model"].isin(candidate_models)].copy()

    g = x.groupby("Model", as_index=False)[["RMSE", "MAE", "NRMSE_percent", "NMAE_percent", "R2"]].mean()

    rank = pd.DataFrame({"Model": g["Model"]})
    rank["r_rmse"] = g["RMSE"].rank(method="average", ascending=True)
    rank["r_mae"] = g["MAE"].rank(method="average", ascending=True)
    rank["r_nrmse"] = g["NRMSE_percent"].rank(method="average", ascending=True)
    rank["r_nmae"] = g["NMAE_percent"].rank(method="average", ascending=True)
    rank["r_r2"] = g["R2"].rank(method="average", ascending=False)
    rank["mean_rank"] = rank[["r_rmse", "r_mae", "r_nrmse", "r_nmae", "r_r2"]].mean(axis=1)

    return rank.sort_values(["mean_rank", "Model"])["Model"].head(3).tolist()


def aggregate_cross_dataset(df: pd.DataFrame) -> pd.DataFrame:
    return (
        df.groupby(["Model", "Horizon"], as_index=False)[
            ["RMSE", "MAE", "R2", "NRMSE_percent", "NMAE_percent"]
        ]
        .mean()
    )


def apply_axis_format(ax, metric: str) -> None:
    ax.grid(True, axis="y", linestyle="--", linewidth=0.42, color="#D8E7F3")
    ax.set_axisbelow(True)

    for spine in ax.spines.values():
        spine.set_linewidth(0.75)
        spine.set_color("#334E68")

    ax.yaxis.set_major_locator(MaxNLocator(nbins=4, prune=None))

    if metric == "R2":
        ax.ticklabel_format(axis="y", style="plain", useOffset=False)
        y = []
        for line in ax.lines:
            y.extend(line.get_ydata())
        if y:
            ymin = float(np.nanmin(y))
            ymax = float(np.nanmax(y))
            span = max(ymax - ymin, 0.006)
            ax.set_ylim(ymin - 0.18 * span, ymax + 0.18 * span)


def plot_top3_horizon(df: pd.DataFrame, models: list[str], out_pdf: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(MANUSCRIPT_WIDTH, THREE_PANEL_HEIGHT))

    # Tighten the y-label padding and inter-panel spacing so long labels such as
    # NRMSE (%) are not clipped while preserving a compact manuscript layout.
    fig.subplots_adjust(
        left=0.088,
        right=0.992,
        bottom=0.225,
        top=0.775,
        wspace=0.46,
    )

    handles = []
    labels = []

    for ax, (metric, ylabel) in zip(axes, METRIC_PANELS):
        for model in models:
            sub = df[df["Model"] == model].sort_values("Horizon").copy()
            if sub.empty:
                continue

            color = MODEL_COLOR.get(model, "#4E79A7")
            marker = MODEL_MARKER.get(model, "o")
            linestyle = MODEL_LINESTYLE.get(model, "-")

            line, = ax.plot(
                sub["Horizon"],
                sub[metric],
                color=color,
                linestyle=linestyle,
                marker=marker,
                markersize=4.2 if marker != "*" else 6.0,
                markerfacecolor=color,
                markeredgecolor="white",
                markeredgewidth=0.45,
                linewidth=1.35 if model not in ["A6 PRX-Net", "PRX-Net"] else 1.65,
                label=MODEL_LABEL.get(model, model),
            )

            if metric == METRIC_PANELS[0][0]:
                handles.append(line)
                labels.append(MODEL_LABEL.get(model, model))

        ax.set_xlabel("Forecast horizon (h)", labelpad=6)
        ax.set_ylabel(ylabel, labelpad=2)
        ax.tick_params(axis="y", pad=2)
        ax.set_xticks(sorted(df["Horizon"].unique()))
        apply_axis_format(ax, metric)

    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.965),
        ncol=min(3, len(labels)),
        frameon=False,
        columnspacing=1.05,
        handlelength=1.80,
        handletextpad=0.40,
    )

    fig.savefig(out_pdf, bbox_inches="tight", pad_inches=0.025)
    plt.close(fig)
    print(f"[WRITE] {out_pdf}")


def main() -> None:
    ablation_csv = TAB_IN / "ablation_all_horizon.csv"
    sota_csv = TAB_IN / "sota_all_horizon.csv"

    if not ablation_csv.exists():
        raise FileNotFoundError(f"Missing {ablation_csv}")
    if not sota_csv.exists():
        raise FileNotFoundError(f"Missing {sota_csv}")

    ablation = normalize_columns(pd.read_csv(ablation_csv))
    sota = normalize_columns(pd.read_csv(sota_csv))

    for code in DATASET_CODES:
        d = ablation[ablation["Dataset"].str.contains(code, case=False, regex=False)].copy()
        if d.empty:
            d = ablation[ablation["Dataset"].str.contains(DATASET_TO_REGION[code], case=False, regex=False)].copy()
        if d.empty:
            print(f"[SKIP] No ablation rows for {code}")
            continue

        top3 = score_models_for_top3(d)
        plot_top3_horizon(d, top3, FIG_ABL / f"{code}_ablation_top3_horizon_plot.pdf")

    ablation_cross = aggregate_cross_dataset(ablation)
    ablation_top3 = score_models_for_top3(ablation_cross)
    plot_top3_horizon(
        ablation_cross,
        ablation_top3,
        FIG_ABL / "ablation_cross_dataset_top3_horizon_plot.pdf",
    )

    for code in DATASET_CODES:
        d = sota[sota["Dataset"].str.contains(code, case=False, regex=False)].copy()
        if d.empty:
            d = sota[sota["Dataset"].str.contains(DATASET_TO_REGION[code], case=False, regex=False)].copy()
        if d.empty:
            print(f"[SKIP] No SOTA rows for {code}")
            continue

        top3 = score_models_for_top3(d)
        plot_top3_horizon(d, top3, FIG_SOTA / f"{code}_sota_top3_horizon_plot.pdf")

    sota_cross = aggregate_cross_dataset(sota)
    sota_top3 = score_models_for_top3(sota_cross)
    plot_top3_horizon(
        sota_cross,
        sota_top3,
        FIG_SOTA / "sota_cross_dataset_top3_horizon_plot.pdf",
    )

    print("\nDone. Colored ablation and SOTA horizon plots regenerated with unchanged filenames.")
    print("Main fix: closer y-axis labels, reduced inter-panel spacing, and safe PDF bounding box.")


if __name__ == "__main__":
    main()
