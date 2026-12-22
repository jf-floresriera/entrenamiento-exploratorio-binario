# -*- coding: utf-8 -*-
"""
Fig. S2 (Etapa 1): desempeno, eficiencia y metricas ambientales de los 6 clasificadores IQA.

Misma disposicion que la Fig. S2 original (2 x 3 paneles de barras):
  (a) Accuracy y F1-macro      (b) Precision y recall (macro)   (c) ROC-AUC y kappa de Cohen
  (d) Throughput (img/s)       (e) Energia por corrida (kWh)    (f) CO2 por corrida (kg CO2-eq)
Datos nuevos: conjunto de PRUEBA (n = 1.118), tres corridas (semillas 42, 123, 2026).
Barra = media de las 3 corridas; barra de error = +-1 DE; puntos = cada corrida.
Throughput = 1 / (s por imagen), calculado por corrida y luego promediado.
Estilo como la Fig. 2: Times New Roman, negritas, letras (a)-(f).

Uso:
  python scripts/figuraS2_stage1.py --repo . --out results/figuras
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

MODELS = [("densenet201", "DenseNet201"), ("resnet50", "ResNet50"), ("inceptionv3", "InceptionV3"),
          ("xception", "Xception"), ("yolov8n_cls", "YOLOv8n-cls"), ("yolo11n_cls", "YOLOv11n-cls")]
C1, C2 = "#1f4e79", "#3a3a3a"   # azul marino y gris oscuro, como la Fig. S2 original

plt.style.use("default")
plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"],
    "axes.linewidth": 1.2, "axes.labelweight": "bold", "axes.titleweight": "bold",
    "axes.labelsize": 15, "xtick.labelsize": 12.5, "ytick.labelsize": 13,
    "legend.fontsize": 12, "figure.dpi": 300, "savefig.dpi": 600,
    "pdf.fonttype": 42, "ps.fonttype": 42,
})


def tint(color, a):
    r, g, b = matplotlib.colors.to_rgb(color)
    return (1 - a + a * r, 1 - a + a * g, 1 - a + a * b)


def fmt(ax):
    for sp in ax.spines.values():
        sp.set_linewidth(1.1)
    ax.tick_params(axis="both", direction="out", width=1.1, length=4.0, pad=3)
    ax.grid(True, axis="y", linestyle="--", linewidth=0.55, color=tint("#b0b0b0", 0.40), zorder=0)
    ax.set_axisbelow(True)


def heading(ax, lab, title):
    ax.text(0.0, 1.03, lab, transform=ax.transAxes, fontsize=18, fontweight="bold", va="bottom", ha="left")
    ax.text(0.5, 1.03, title, transform=ax.transAxes, fontsize=14, fontweight="bold", va="bottom", ha="center")


def bars(ax, runs, series, ylim, ylabel, decimals, legend_loc="lower left"):
    """series: lista de (columna, etiqueta, color). runs: dict modelo -> DataFrame de 3 corridas."""
    x = np.arange(len(MODELS))
    k = len(series)
    w = 0.78 / k
    rng = np.random.default_rng(0)
    top = ylim[1]
    for i, (col, label, color) in enumerate(series):
        off = (i - (k - 1) / 2) * w
        vals = [runs[m][col].values for m, _ in MODELS]
        mean = np.array([v.mean() for v in vals]); sd = np.array([v.std(ddof=1) for v in vals])
        ax.bar(x + off, mean, w * 0.92, color=color, edgecolor="black", linewidth=0.6, label=label, zorder=2)
        ax.errorbar(x + off, mean, yerr=sd, fmt="none", ecolor="black", elinewidth=1.1, capsize=3.0, zorder=3)
        for j, v in enumerate(vals):
            ax.scatter(x[j] + off + rng.uniform(-w * 0.18, w * 0.18, len(v)), v, s=11, facecolor="white",
                       edgecolor="black", linewidth=0.6, zorder=4)
            ytxt = max(mean[j] + sd[j], v.max()) + (top - ylim[0]) * 0.012
            ax.text(x[j] + off, ytxt, f"{mean[j]:.{decimals}f}", ha="center", va="bottom",
                    fontsize=9.5 if k > 1 else 11, fontweight="bold", rotation=90 if k > 1 else 0, zorder=5)
    ax.set_xticks(x); ax.set_xticklabels([n for _, n in MODELS], rotation=35, ha="right")
    ax.set_ylim(*ylim); ax.set_ylabel(ylabel); ax.set_xlabel("Model")
    if k > 1:
        ax.legend(loc=legend_loc, frameon=True, framealpha=1.0, edgecolor="0.6", fancybox=False)
    fmt(ax)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(Path(a.repo) / "results" / "TableS2_per_run.csv")
    df["throughput"] = 1.0 / df["test_sec_per_image_mean"]
    runs = {m: df[df["model"] == m].sort_values("seed") for m, _ in MODELS}
    for m, _ in MODELS:
        assert len(runs[m]) == 3, m

    fig, axes = plt.subplots(2, 3, figsize=(15.5, 10.2))
    perf_lim = (0.80, 1.032)
    bars(axes[0, 0], runs, [("test_accuracy", "Accuracy", C1), ("test_f1_macro", "F1-macro", C2)],
         perf_lim, "Score", 3)
    heading(axes[0, 0], "(a)", "Accuracy and F1-macro")
    bars(axes[0, 1], runs, [("test_precision_macro", "Precision (macro)", C1),
                            ("test_recall_macro", "Recall (macro)", C2)], perf_lim, "Score", 3)
    heading(axes[0, 1], "(b)", "Precision and Recall")
    bars(axes[0, 2], runs, [("test_roc_auc", "ROC-AUC", C1), ("test_kappa", "Cohen's κ", C2)],
         perf_lim, "Score", 3)
    heading(axes[0, 2], "(c)", "ROC-AUC and Cohen's Kappa")

    tmax = df["throughput"].max()
    bars(axes[1, 0], runs, [("throughput", "Throughput", C2)], (0, tmax * 1.18), "Throughput (images/s)", 1)
    heading(axes[1, 0], "(d)", "Inference Throughput per Model")
    emax = df["energy_kwh"].max()
    bars(axes[1, 1], runs, [("energy_kwh", "Energy", C2)], (0, emax * 1.20), "Energy Consumption (kWh)", 3)
    heading(axes[1, 1], "(e)", "Energy Consumption per Training Run")
    cmax = df["co2_kg"].max() * 1000
    df_g = {m: r.assign(co2_g=r["co2_kg"] * 1000) for m, r in runs.items()}
    bars(axes[1, 2], df_g, [("co2_g", "CO2", C2)], (0, cmax * 1.20), "CO$_2$ Emissions (g CO$_2$-eq)", 1)
    heading(axes[1, 2], "(f)", "CO$_2$ Emissions per Training Run")

    h = [Patch(facecolor="white", edgecolor="black", label="Bar: mean of 3 runs"),
         Line2D([], [], color="black", lw=1.1, marker="_", markersize=10, label="Error bar: ± 1 SD"),
         Line2D([], [], color="none", marker="o", markerfacecolor="white", markeredgecolor="black",
                markersize=5, label="Points: individual runs (seeds 42, 123, 2026)")]
    fig.tight_layout(rect=(0, 0.04, 1, 1), h_pad=2.2, w_pad=1.6)
    fig.legend(handles=h, loc="lower center", ncol=3, frameon=False, fontsize=13, bbox_to_anchor=(0.5, 0.0))
    for ext in ("png", "pdf", "tiff", "eps"):
        fig.savefig(out / f"FigureS2_stage1_metrics_3seeds.{ext}", dpi=600, bbox_inches="tight", pad_inches=0.05,
                    **({"pil_kwargs": {"compression": "tiff_lzw"}} if ext == "tiff" else {}))
    plt.close(fig)

    cols = ["test_accuracy", "test_f1_macro", "test_precision_macro", "test_recall_macro", "test_roc_auc",
            "test_kappa", "throughput", "energy_kwh", "co2_kg"]
    res = df.groupby("model")[cols].agg(["mean", lambda s: s.std(ddof=1)])
    res.columns = [f"{c}_{'mean' if s == 'mean' else 'SD'}" for c, s in res.columns]
    res = res.loc[[m for m, _ in MODELS]]
    res.to_csv(out / "FigureS2_values_mean_SD.csv")
    print(res.round(4).T.to_string())


if __name__ == "__main__":
    main()
