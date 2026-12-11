# -*- coding: utf-8 -*-
"""
Figura 2 (Etapa 1): dinamica de entrenamiento y matriz de confusion de test.

Mismo estilo que el script del manuscrito entregado
(Drive: "stage1_Figure 2_Training_dynamics_and_test_set.py"): Times New Roman,
negritas, letras de panel (a)-(r), 6 filas x 3 columnas (Accuracy | Loss | Matriz).

Diferencias a proposito:
  * Los datos se LEEN de las corridas (history.csv y metrics.json), no se digitan.
  * YOLO: como en el articulo, Top-1 y Top-5 accuracy (de yolo/results.csv), porque
    Ultralytics-cls no registra la exactitud de entrenamiento.
  * La escala de color de la matriz se ajusta al n del test nuevo (559 por clase).

Uso:
  python scripts/figura2_stage1.py --runs E:/stage1_runs --seed 42 --out E:/stage1_runs/figuras
  python scripts/figura2_stage1.py --runs E:/stage1_runs --seed all   (matriz sumada de las 3 semillas)
"""
import argparse
import json
import os
import string
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize

MODELS = [("densenet201", "DenseNet201", "cnn"), ("resnet50", "ResNet50", "cnn"),
          ("inceptionv3", "InceptionV3", "cnn"), ("xception", "Xception", "cnn"),
          ("yolov8n_cls", "YOLOv8n-cls", "yolo"), ("yolo11n_cls", "YOLOv11n-cls", "yolo")]

plt.style.use("default")
plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"],
    "axes.linewidth": 1.2, "axes.labelweight": "bold", "axes.titleweight": "bold",
    "axes.titlesize": 15.5, "axes.labelsize": 17, "xtick.labelsize": 15, "ytick.labelsize": 15,
    "legend.fontsize": 14.5, "figure.dpi": 300, "savefig.dpi": 600, "savefig.pad_inches": 0.04,
    "pdf.fonttype": 42, "ps.fonttype": 42,
})


def load(runs: Path, key: str, kind: str, seed: str):
    seeds = sorted(int(p.name.split("_seed")[1]) for p in runs.glob(f"{key}_seed*") if (p / "metrics.json").exists())
    if not seeds:
        return None
    s = seeds[0] if seed == "all" else int(seed)
    if s not in seeds:
        return None
    d = runs / f"{key}_seed{s}"
    h = pd.read_csv(d / "history.csv")
    cms = [np.array(json.load(open(runs / f"{key}_seed{x}" / "metrics.json"))["test"]["cm"])
           for x in (seeds if seed == "all" else [s])]
    out = dict(type=kind, epochs=h["epoch"].values, train_acc=h["train_acc"].values, val_acc=h["val_acc"].values,
               train_loss=h["train_loss"].values, val_loss=h["val_loss"].values, cm=sum(cms),
               n_seeds=len(cms))
    if kind == "yolo":   # igual que el articulo: Top-1 y Top-5 de validacion de Ultralytics
        res = pd.read_csv(d / "yolo" / "results.csv")
        res.columns = [c.strip() for c in res.columns]
        out["top1_acc"] = res["metrics/accuracy_top1"].values
        out["top5_acc"] = res["metrics/accuracy_top5"].values
    return out


def set_panel_heading(ax, model_name, panel_label="", y=1.035, label_x=0.0, model_x=0.5):
    if panel_label:
        ax.text(label_x, y, panel_label, transform=ax.transAxes, fontsize=19, fontweight="bold",
                va="bottom", ha="left", clip_on=False)
    ax.text(model_x, y, model_name, transform=ax.transAxes, fontsize=15.5, fontweight="bold",
            va="bottom", ha="center", clip_on=False)


def format_axes(ax):
    for sp in ax.spines.values():
        sp.set_linewidth(1.1)
    ax.tick_params(axis="both", direction="out", width=1.1, length=4.0, labelsize=15, pad=3)
    ax.grid(True, linestyle="--", linewidth=0.55, alpha=0.40)


LEG = dict(frameon=False, fontsize=14.5, handlelength=2.0, borderaxespad=0.25, labelspacing=0.30,
           handletextpad=0.50, borderpad=0.15)


def plot_accuracy(ax, name, d, lab):
    if d["type"] == "cnn":
        ax.plot(d["epochs"], d["train_acc"], marker="o", linewidth=2.0, markersize=4.5, label="Training accuracy")
        ax.plot(d["epochs"], d["val_acc"], marker="s", linestyle="--", linewidth=2.0, markersize=4.5,
                label="Validation accuracy")
    else:   # YOLO-cls no registra exactitud de entrenamiento: Top-1 / Top-5, como en el articulo
        ax.plot(d["epochs"], d["top1_acc"], marker="o", linewidth=2.0, markersize=4.5, label="Top-1 accuracy")
        ax.plot(d["epochs"], d["top5_acc"], marker="s", linestyle="--", linewidth=2.0, markersize=4.5,
                label="Top-5 accuracy")
    set_panel_heading(ax, name, lab)
    format_axes(ax)
    ax.legend(loc="lower right", **LEG)


def plot_loss(ax, name, d, lab):
    ax.plot(d["epochs"], d["train_loss"], marker="o", linewidth=2.0, markersize=4.5, label="Training loss")
    ax.plot(d["epochs"], d["val_loss"], marker="s", linestyle="--", linewidth=2.0, markersize=4.5,
            label="Validation loss")
    set_panel_heading(ax, name, lab)
    format_axes(ax)
    ax.legend(loc="upper right", **LEG)


def plot_cm(ax, name, cm, lab, vmax):
    im = ax.imshow(cm, cmap="Blues", norm=Normalize(vmin=0, vmax=vmax))
    ax.set_xticks([0, 1]); ax.set_yticks([0, 1])
    ax.set_xticklabels(["Bad", "Good"]); ax.set_yticklabels(["Bad", "Good"])
    ax.tick_params(axis="both", labelsize=15, pad=3)
    for i in range(2):
        for j in range(2):
            v = int(cm[i, j])
            ax.text(j, i, f"{v}", ha="center", va="center", fontsize=18, fontweight="bold",
                    color="white" if v > vmax / 2 else "black")
    set_panel_heading(ax, name, lab, label_x=-0.22)
    for e in np.arange(-0.5, 2, 1):
        ax.axhline(e, color="black", linewidth=1.0); ax.axvline(e, color="black", linewidth=1.0)
    cb = plt.colorbar(im, ax=ax, fraction=0.042, pad=0.025, aspect=24)
    cb.ax.tick_params(labelsize=14, width=1.0, length=3.5, pad=2)
    return cb


def shift_left(ax, cb, s=0.018):
    p = ax.get_position(); ax.set_position([p.x0 - s, p.y0, p.width, p.height])
    p = cb.ax.get_position(); cb.ax.set_position([p.x0 - s, p.y0, p.width, p.height])


FORMATS = ("png", "tiff", "pdf", "svg")


def save(fig, out: Path, name):
    for ext in FORMATS:
        fig.savefig(out / f"{name}.{ext}", dpi=600 if ext in ("png", "tiff") else None,
                    bbox_inches="tight", pad_inches=0.04)
    print("Guardado:", out / f"{name}.png")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default=os.environ.get("STAGE1_OUT_DIR", "E:/stage1_runs"))
    ap.add_argument("--seed", default="42", help="semilla a graficar, o 'all' para sumar las matrices")
    ap.add_argument("--out", default=None)
    ap.add_argument("--formats", nargs="+", default=None, help="p. ej. png pdf (git) o png tiff pdf svg")
    a = ap.parse_args()
    global FORMATS
    if a.formats:
        FORMATS = tuple(a.formats)
    runs = Path(a.runs)
    out = Path(a.out or runs / "figuras"); out.mkdir(parents=True, exist_ok=True)
    data = [(n, load(runs, k, t, a.seed)) for k, n, t in MODELS]
    data = [(n, d) for n, d in data if d is not None]
    if not data:
        raise SystemExit("No hay corridas terminadas en " + str(runs))
    vmax = max(int(d["cm"].sum(axis=1).max()) for _, d in data)
    max_ep = max(int(d["epochs"].max()) for _, d in data)
    ticks = np.arange(1, max_ep + 1, 2 if max_ep <= 13 else 4)
    loss_max = max(float(np.nanmax(np.r_[d["train_loss"], d["val_loss"]])) for _, d in data) * 1.1
    tag = f"seed{a.seed}"
    letters = string.ascii_lowercase

    # ---- Panel principal: N modelos x 3 columnas ----
    nr = len(data)
    fig, axes = plt.subplots(nr, 3, figsize=(12.0, 16.0 * nr / 6 + 0.6), sharex="col", sharey="col",
                             gridspec_kw={"width_ratios": [1.20, 1.20, 1.00]}, squeeze=False)
    k, cbs = 0, []
    for r, (name, d) in enumerate(data):
        plot_accuracy(axes[r, 0], name, d, f"({letters[k]})"); k += 1
        plot_loss(axes[r, 1], name, d, f"({letters[k]})"); k += 1
        cbs.append((axes[r, 2], plot_cm(axes[r, 2], name, d["cm"], f"({letters[k]})", vmax))); k += 1
    fig.subplots_adjust(left=0.090, right=0.985, bottom=0.068 * 6 / max(nr, 3), top=0.975, wspace=0.27, hspace=0.52)
    fig.canvas.draw()
    for ax, cb in cbs:
        shift_left(ax, cb)
    for r in range(nr):
        for c in (0, 1):
            axes[r, c].set_xlim(1, max_ep); axes[r, c].set_xticks(ticks)
        axes[r, 0].set_ylim(0.78, 1.02); axes[r, 1].set_ylim(0.0, loss_max)
        if r < nr - 1:
            for c in range(3):
                axes[r, c].tick_params(axis="x", labelbottom=False)
    fig.canvas.draw()
    ba, bl, bc = (axes[-1, c].get_position() for c in range(3))
    yb = ba.y0 - 0.045 * 6 / max(nr, 3)
    fig.text((ba.x0 + bl.x1) / 2, yb, "Epochs", ha="center", va="center", fontsize=18, fontweight="bold")
    fig.text((bc.x0 + bc.x1) / 2, yb, "Predicted label", ha="center", va="center", fontsize=18, fontweight="bold")
    lr = max(0, nr // 2 - 1)
    axes[lr, 0].set_ylabel("Accuracy", fontsize=18, fontweight="bold", labelpad=12)
    axes[lr, 1].set_ylabel("Loss", fontsize=18, fontweight="bold", labelpad=12)
    axes[lr, 2].set_ylabel("True label", fontsize=18, fontweight="bold", labelpad=14)
    save(fig, out, f"01_panel_stage1_accuracy_loss_confusion_{tag}")
    plt.close(fig)

    # ---- Una figura por modelo ----
    for name, d in data:
        fig, ax = plt.subplots(1, 3, figsize=(11.5, 4.2), gridspec_kw={"width_ratios": [1.20, 1.20, 1.00]})
        plot_accuracy(ax[0], name, d, "(a)"); plot_loss(ax[1], name, d, "(b)")
        cb = plot_cm(ax[2], name, d["cm"], "(c)", vmax)
        for c in (0, 1):
            ax[c].set_xlabel("Epochs"); ax[c].set_xticks(d["epochs"] if len(d["epochs"]) <= 8 else ticks)
        ax[0].set_ylabel("Accuracy"); ax[0].set_ylim(0.78, 1.02); ax[1].set_ylabel("Loss")
        ax[2].set_xlabel("Predicted label"); ax[2].set_ylabel("True label")
        fig.subplots_adjust(left=0.075, right=0.985, bottom=0.20, top=0.84, wspace=0.25)
        fig.canvas.draw(); shift_left(ax[2], cb)
        save(fig, out, f"02_individual_stage1_{name.lower().replace('-', '_')}_{tag}")
        plt.close(fig)
    print("Figuras en", out)


if __name__ == "__main__":
    main()
