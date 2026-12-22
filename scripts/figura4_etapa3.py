"""
Figura 4 del manuscrito (Etapa 3): curvas de entrenamiento y validación y
matrices de confusión a nivel de lesión de los seis modelos evaluados
(detección y clasificación de mancha de asfalto, roya común y daño por
gusano cogollero en maíz).

- Curvas: embebidas abajo (historial de entrenamiento de cada U-Net).
- Matrices: se leen de results/etapa3/etapa3.json ("principal_30img"),
  las mismas que dan la Tabla S6 del material suplementario
  (30 imágenes de prueba, 795 lesiones de referencia). La columna
  "Undet." cuenta las lesiones de referencia sin píxeles predichos.
- Antes de guardar, el script comprueba que ningún texto de la figura se
  superponga con otro.

Uso:
    python scripts/figura4_etapa3.py

Salida (PNG, TIFF-LZW, PDF y SVG a 600 dpi) en results/figuras/.
"""

from pathlib import Path
import string

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.ticker import MaxNLocator, MultipleLocator
from matplotlib.gridspec import GridSpec


# ============================================================
# CONFIGURACIÓN GENERAL
# ============================================================

# Carpeta de salida: SIEMPRE junto a este archivo .py, sin importar desde
# que directorio se ejecute el script.
OUTPUT_DIR = Path(__file__).resolve().parent.parent / "results" / "figuras"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Nombre base del archivo de salida. Cámbielo aquí si la figura pasa a
# numerarse distinto en el manuscrito (p. ej. "Figure_4_stage3_panel").
FIGURE_BASENAME = "Figure4_stage3_lesion_level"

plt.style.use("default")

plt.rcParams["font.family"] = "serif"
plt.rcParams["font.serif"] = ["DejaVu Serif"]  # misma fuente que la versión anterior
plt.rcParams["axes.linewidth"] = 1.2
plt.rcParams["axes.labelweight"] = "bold"
plt.rcParams["axes.titleweight"] = "bold"
plt.rcParams["axes.titlesize"] = 14.5
plt.rcParams["axes.labelsize"] = 15
plt.rcParams["xtick.labelsize"] = 12
plt.rcParams["ytick.labelsize"] = 12
plt.rcParams["legend.fontsize"] = 11.5
plt.rcParams["figure.dpi"] = 300
plt.rcParams["savefig.dpi"] = 600
plt.rcParams["savefig.pad_inches"] = 0.04
plt.rcParams["pdf.fonttype"] = 42
plt.rcParams["ps.fonttype"] = 42


# ============================================================
# CLASES DEL CONJUNTO DE PRUEBA
# ============================================================

CLASS_ABBREV = ["TS", "CR", "FAW"]

CLASS_LEGEND = [
    "TS = Tar spot",
    "CR = Common rust",
    "FAW = Fall armyworm",
    "Undet. = Undetected lesion",
]


# ============================================================
# DATOS EMBEBIDOS: CURVAS DE ENTRENAMIENTO Y VALIDACIÓN
# (extraídos de "data real.xlsx", hoja de Stage 3)
#
# Las curvas de U-Net (ResNet34) aplican también a los modelos híbridos
# U-Net-ResNet34-SVM y U-Net-ResNet34-XGBoost, que comparten esa línea base.
# ============================================================

STAGE3_CURVES = {
    "U-Net (ResNet34)": {
        "epochs": np.array([
            1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18,
            19, 20, 21,
        ]),
        "train_acc": np.array([
            0.811352, 0.898026, 0.953004, 0.973418, 0.982708, 0.984748,
            0.984685, 0.986628, 0.989629, 0.987841, 0.987824, 0.987767,
            0.990608, 0.986229, 0.990457, 0.986174, 0.989080, 0.988816,
            0.990880, 0.988293, 0.989918,
        ]),
        "val_acc": np.array([
            0.800085, 0.935090, 0.949634, 0.959152, 0.975346, 0.965354,
            0.975270, 0.978763, 0.979315, 0.980326, 0.976058, 0.981798,
            0.980752, 0.981345, 0.975976, 0.976779, 0.977184, 0.981506,
            0.977135, 0.980269, 0.975049,
        ]),
        "train_loss": np.array([
            1.401511, 1.128633, 0.940564, 0.804161, 0.699221, 0.640303,
            0.571066, 0.516719, 0.489298, 0.442621, 0.411311, 0.385810,
            0.361614, 0.369666, 0.377602, 0.314528, 0.297993, 0.279271,
            0.268571, 0.256184, 0.244384,
        ]),
        "val_loss": np.array([
            1.453394, 1.095390, 0.949253, 0.894516, 0.742299, 0.746299,
            0.724205, 0.718199, 0.649041, 0.605803, 0.640322, 0.617943,
            0.628295, 0.586742, 0.569541, 0.552311, 0.590791, 0.586196,
            0.592279, 0.561109, 0.602286,
        ]),
    },

    "U-Net (ResNet50)": {
        "epochs": np.array([
            1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18,
            19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29,
        ]),
        "train_acc": np.array([
            0.431455, 0.853849, 0.956558, 0.975334, 0.978414, 0.981341,
            0.984782, 0.986788, 0.985650, 0.986221, 0.989052, 0.989675,
            0.989430, 0.990826, 0.991298, 0.991450, 0.991961, 0.991420,
            0.991145, 0.992399, 0.991739, 0.991129, 0.992786, 0.992018,
            0.992596, 0.992704, 0.993264, 0.992601, 0.992653,
        ]),
        "val_acc": np.array([
            0.767801, 0.940232, 0.971574, 0.963908, 0.975450, 0.972961,
            0.973659, 0.975751, 0.980523, 0.980820, 0.974218, 0.977974,
            0.973989, 0.978127, 0.981587, 0.981646, 0.980339, 0.981609,
            0.980063, 0.981731, 0.976756, 0.979455, 0.982472, 0.981110,
            0.984731, 0.983556, 0.983639, 0.984673, 0.983984,
        ]),
        "train_loss": np.array([
            1.008855, 0.693945, 0.498288, 0.407655, 0.354212, 0.319285,
            0.297175, 0.276491, 0.271406, 0.258391, 0.244292, 0.237519,
            0.235128, 0.221586, 0.219280, 0.212435, 0.207377, 0.207004,
            0.199244, 0.193867, 0.189842, 0.188453, 0.182859, 0.176228,
            0.171996, 0.170473, 0.169151, 0.166437, 0.161118,
        ]),
        "val_loss": np.array([
            0.787796, 0.600923, 0.475327, 0.403789, 0.390268, 0.347318,
            0.331254, 0.340382, 0.327060, 0.305795, 0.284176, 0.337126,
            0.291047, 0.303582, 0.310305, 0.348482, 0.322178, 0.336875,
            0.319181, 0.312132, 0.306291, 0.311296, 0.322096, 0.289631,
            0.361984, 0.352003, 0.307277, 0.363591, 0.347458,
        ]),
    },

    "U-Net (EfficientNet-B3)": {
        "epochs": np.array([
            1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18,
            19, 20, 21, 22, 23, 24, 25, 26, 27, 28,
        ]),
        "train_acc": np.array([
            0.734466, 0.953095, 0.968148, 0.974700, 0.977891, 0.978406,
            0.980735, 0.983370, 0.983386, 0.985981, 0.986857, 0.986348,
            0.986626, 0.988546, 0.988288, 0.989325, 0.989362, 0.990632,
            0.990514, 0.990300, 0.991361, 0.991798, 0.991770, 0.991884,
            0.992075, 0.992682, 0.992887, 0.993012,
        ]),
        "val_acc": np.array([
            0.950703, 0.960536, 0.973465, 0.962909, 0.976094, 0.977772,
            0.981063, 0.981581, 0.981573, 0.979911, 0.978373, 0.981226,
            0.980998, 0.981461, 0.980703, 0.981124, 0.982833, 0.980537,
            0.982890, 0.982227, 0.982551, 0.982198, 0.982172, 0.982002,
            0.982957, 0.982395, 0.981261, 0.982692,
        ]),
        "train_loss": np.array([
            0.793102, 0.573173, 0.461950, 0.403239, 0.362834, 0.340558,
            0.318508, 0.302322, 0.292723, 0.278227, 0.264652, 0.256362,
            0.248759, 0.234427, 0.231864, 0.223631, 0.219691, 0.212550,
            0.208398, 0.206522, 0.201238, 0.195681, 0.195503, 0.189997,
            0.187346, 0.180829, 0.179954, 0.175336,
        ]),
        "val_loss": np.array([
            0.628372, 0.500378, 0.423479, 0.374811, 0.354115, 0.359824,
            0.375024, 0.371929, 0.383213, 0.342461, 0.328240, 0.329617,
            0.332887, 0.350307, 0.362193, 0.364946, 0.404941, 0.435515,
            0.394521, 0.378765, 0.419509, 0.479698, 0.352531, 0.412373,
            0.384886, 0.407662, 0.452746, 0.434913,
        ]),
    },

    "U-Net (DenseNet121)": {
        "epochs": np.array([
            1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16,
        ]),
        "train_acc": np.array([
            0.671520, 0.939283, 0.966958, 0.968792, 0.973571, 0.975932,
            0.982508, 0.983680, 0.987213, 0.987624, 0.987833, 0.989783,
            0.989961, 0.990510, 0.991563, 0.991814,
        ]),
        "val_acc": np.array([
            0.886621, 0.953427, 0.972193, 0.966160, 0.915928, 0.974093,
            0.980352, 0.976099, 0.981168, 0.977486, 0.982009, 0.979016,
            0.980305, 0.981289, 0.974521, 0.978317,
        ]),
        "train_loss": np.array([
            0.781345, 0.528524, 0.415524, 0.369528, 0.337624, 0.308192,
            0.284735, 0.273388, 0.252719, 0.244814, 0.238531, 0.228835,
            0.221242, 0.215424, 0.209093, 0.206770,
        ]),
        "val_loss": np.array([
            0.594417, 0.452540, 0.409874, 0.352777, 0.361909, 0.333195,
            0.359194, 0.325436, 0.389414, 0.334461, 0.377685, 0.349485,
            0.329510, 0.393538, 0.377184, 0.394595,
        ]),
    },

}


# ============================================================
# DATOS EMBEBIDOS: MATRICES DE CONFUSIÓN (conjunto de prueba, 30 imágenes, 795 lesiones)
# Orden de filas y columnas: TS (Tar spot), CR (Common rust),
# FAW (Fall armyworm).
# ============================================================

# Matrices leídas de results/etapa3/etapa3.json ("principal_30img"),
# las mismas que dan la Tabla S6 del material suplementario.
# En el JSON la columna 0 es "no detectada"; aquí se pasa al final.
import json as _json
_SRC = Path(__file__).resolve().parent.parent / "results" / "etapa3" / "etapa3.json"
_RAW = _json.load(open(_SRC, encoding="utf-8"))["principal_30img"]["matrices"]
_NAMES = {
    "U-Net (R34)": "U-Net (ResNet34)", "U-Net (R50)": "U-Net (ResNet50)",
    "U-Net (EB3)": "U-Net (EfficientNet-B3)", "U-Net (DN121)": "U-Net (DenseNet121)",
    "R34–SVM": "U-Net-ResNet34-SVM", "R34–XGBoost": "U-Net-ResNet34-XGBoost",
}
STAGE3_CMS = {}
for _k, _m in _RAW.items():
    _m = np.array(_m)
    STAGE3_CMS[_NAMES[_k]] = np.column_stack([_m[:, 1:], _m[:, 0]])
for _m in STAGE3_CMS.values():
    assert list(_m.sum(axis=1)) == [261, 303, 231] and _m.sum() == 795
PRED_CLASSES = ["TS", "CR", "FAW", "Undet."]


# ============================================================
# GUARDADO MULTIFORMATO
# ============================================================

def save_figure(fig, filename_base):
    base = OUTPUT_DIR / filename_base

    fig.savefig(base.with_suffix(".png"), dpi=600, bbox_inches="tight", pad_inches=0.04)
    fig.savefig(
        base.with_suffix(".tiff"),
        dpi=600,
        bbox_inches="tight",
        pad_inches=0.04,
        pil_kwargs={"compression": "tiff_lzw"}
    )
    fig.savefig(base.with_suffix(".pdf"), bbox_inches="tight", pad_inches=0.04)
    fig.savefig(base.with_suffix(".svg"), bbox_inches="tight", pad_inches=0.04)

    print(f"Guardado: {base.with_suffix('.png')}")
    print(f"Guardado: {base.with_suffix('.tiff')}")
    print(f"Guardado: {base.with_suffix('.pdf')}")
    print(f"Guardado: {base.with_suffix('.svg')}")


# ============================================================
# FUNCIONES DE ESTILO
# ============================================================

def set_panel_heading(
    ax,
    model_name,
    panel_label="",
    y=1.035,
    label_x=0.0,
    model_x=0.5,
    title_fontsize=13.5
):
    # Se guardan y se colocan después, cuando se conoce el tamaño final.
    HEADINGS.append((ax, model_name, panel_label, title_fontsize))


HEADINGS = []


def place_headings(fig, gap=0.012):
    """Letra del panel arriba a la izquierda de la celda; título centrado
    sobre el eje. Si se tocan, el título se corre a la derecha y, si hace
    falta, se reduce la fuente. Se verifica que nada quede superpuesto."""
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    inv = fig.transFigure.inverted()
    for ax, name, label, fs in HEADINGS:
        cell = ax.get_subplotspec().get_position(fig)
        # borde superior real del eje (sin la barra de color)
        top = ax.get_position().y1 + 0.006
        x_left = cell.x0 - 0.045
        lab = fig.text(x_left, top, label, fontsize=17, fontweight="bold",
                       ha="left", va="bottom")
        axpos = ax.get_position()
        cx = (axpos.x0 + axpos.x1) / 2
        size = fs
        while True:
            tit = fig.text(cx, top, name, fontsize=size, fontweight="bold",
                           ha="center", va="bottom")
            lb = lab.get_window_extent(r).transformed(inv)
            tb = tit.get_window_extent(r).transformed(inv)
            if tb.x0 >= lb.x1 + gap:
                break
            # correr el título a la derecha lo justo
            shift = lb.x1 + gap - tb.x0
            tit.set_x(cx + shift)
            tb = tit.get_window_extent(r).transformed(inv)
            if tb.x1 <= cell.x1 + 0.03:
                break
            tit.remove()
            size -= 0.5


def set_epoch_ticks(ax, epochs):
    if len(epochs) <= 8:
        ax.set_xticks(epochs)
    else:
        ax.xaxis.set_major_locator(
            MaxNLocator(nbins=7, integer=True, min_n_ticks=4)
        )


def format_axes(ax):
    for spine in ax.spines.values():
        spine.set_linewidth(1.1)

    ax.tick_params(
        axis="both",
        direction="out",
        width=1.1,
        length=4.0,
        labelsize=12,
        pad=3
    )

    ax.grid(
        True,
        linestyle="--",
        linewidth=0.55,
        alpha=0.40
    )


# ============================================================
# CURVAS
# ============================================================

def plot_accuracy_curve(
    ax,
    model_name,
    data,
    panel_label="",
    ylim=None,
    label_x=-0.19,
    title_fontsize=13.5
):
    epochs = data["epochs"]

    ax.plot(
        epochs,
        data["train_acc"],
        marker="o",
        linewidth=1.8,
        markersize=3.8,
        label="Training accuracy"
    )

    ax.plot(
        epochs,
        data["val_acc"],
        marker="s",
        linestyle="--",
        linewidth=1.8,
        markersize=3.8,
        label="Validation accuracy"
    )

    set_panel_heading(
        ax,
        model_name,
        panel_label,
        label_x=label_x,
        title_fontsize=title_fontsize
    )

    ax.set_xlabel("Epochs")
    ax.set_ylabel("Accuracy")

    if ylim is not None:
        ax.set_ylim(*ylim)

    ax.yaxis.set_major_locator(MultipleLocator(0.2))

    set_epoch_ticks(ax, epochs)
    format_axes(ax)

    ax.legend(
        frameon=False,
        loc="lower right",
        fontsize=10.5,
        handlelength=1.8,
        borderaxespad=0.25
    )


def plot_loss_curve(
    ax,
    model_name,
    data,
    panel_label="",
    ylim=None,
    label_x=-0.19,
    title_fontsize=13.5
):
    epochs = data["epochs"]

    ax.plot(
        epochs,
        data["train_loss"],
        marker="o",
        linewidth=1.8,
        markersize=3.8,
        label="Training loss"
    )

    ax.plot(
        epochs,
        data["val_loss"],
        marker="s",
        linestyle="--",
        linewidth=1.8,
        markersize=3.8,
        label="Validation loss"
    )

    set_panel_heading(
        ax,
        model_name,
        panel_label,
        label_x=label_x,
        title_fontsize=title_fontsize
    )

    ax.set_xlabel("Epochs")
    ax.set_ylabel("Loss")

    if ylim is not None:
        ax.set_ylim(*ylim)

    ax.yaxis.set_major_locator(MultipleLocator(0.25))

    set_epoch_ticks(ax, epochs)
    format_axes(ax)

    ax.legend(
        frameon=False,
        loc="upper right",
        fontsize=10.5,
        handlelength=1.8,
        borderaxespad=0.25
    )


# ============================================================
# MATRICES DE CONFUSIÓN
# ============================================================

def plot_confusion_matrix(
    ax,
    model_name,
    cm,
    classes,
    panel_label="",
    vmax=None,
    label_x=-0.28,
    title_fontsize=13.5,
    tick_fontsize=12,
    heading_y=1.035
):
    vmax = vmax if vmax is not None else cm.max()

    im = ax.imshow(
        cm,
        cmap="Blues",
        norm=Normalize(vmin=0, vmax=vmax)
    )

    n = len(classes)

    ncol = cm.shape[1]
    ax.set_xticks(np.arange(ncol))
    ax.set_yticks(np.arange(n))
    ax.set_xticklabels(PRED_CLASSES[:ncol], rotation=0, ha="center")
    ax.set_yticklabels(classes, rotation=0, va="center")
    ax.tick_params(axis="both", labelsize=tick_fontsize, pad=3)

    threshold = vmax / 2.0

    for i in range(n):
        for j in range(ncol):
            value = int(cm[i, j])
            color = "white" if value > threshold else "black"

            ax.text(
                j,
                i,
                f"{value}",
                ha="center",
                va="center",
                fontsize=12,
                fontweight="bold",
                color=color
            )

    set_panel_heading(
        ax,
        model_name,
        panel_label,
        y=heading_y,
        label_x=label_x,
        model_x=0.5,
        title_fontsize=title_fontsize
    )

    ax.set_xlabel("Predicted class", labelpad=5)
    ax.set_ylabel("True class", labelpad=5)

    for edge in np.arange(-0.5, n, 1):
        ax.axhline(edge, color="black", linewidth=1.0)
    for edge in np.arange(-0.5, ncol, 1):
        ax.axvline(edge, color="black", linewidth=1.0)
    ax.axvline(ncol - 1.5, color="black", linewidth=2.2)  # separa "no detectada"

    for spine in ax.spines.values():
        spine.set_linewidth(1.1)

    cbar = plt.colorbar(
        im,
        ax=ax,
        fraction=0.042,
        pad=0.025,
        aspect=24
    )

    cbar.ax.tick_params(
        labelsize=11,
        width=1.0,
        length=3.5,
        pad=2
    )

    return cbar


# ============================================================
# LEYENDA DE ABREVIATURAS (celda libre del panel)
# ============================================================

def draw_class_legend(ax, lines):
    ax.axis("off")

    y = 0.62

    for line in lines:
        ax.text(
            0.5,
            y,
            line,
            transform=ax.transAxes,
            fontsize=13,
            ha="center",
            va="center"
        )
        y -= 0.10


# ============================================================
# PANEL DE STAGE 3
# ============================================================

def build_stage3_panel():
    fig = plt.figure(figsize=(13.2, 17.6))
    gs = GridSpec(
        5,
        3,
        figure=fig,
        width_ratios=[1.20, 1.20, 1.00],
        wspace=0.38,
        hspace=0.52
    )

    # Secuencia de paneles (a)-(n)
    panel_specs = [
        ("acc",  "U-Net (ResNet34)",          (0, 0)),
        ("loss", "U-Net (ResNet34)",          (0, 1)),
        ("cm",   "U-Net (ResNet34)",          (0, 2)),

        ("cm",   "U-Net-ResNet34-SVM",        (1, 0)),
        ("cm",   "U-Net-ResNet34-XGBoost",    (1, 1)),
        ("acc",  "U-Net (ResNet50)",          (1, 2)),

        ("loss", "U-Net (ResNet50)",          (2, 0)),
        ("cm",   "U-Net (ResNet50)",          (2, 1)),
        ("acc",  "U-Net (EfficientNet-B3)",   (2, 2)),

        ("loss", "U-Net (EfficientNet-B3)",   (3, 0)),
        ("cm",   "U-Net (EfficientNet-B3)",   (3, 1)),
        ("acc",  "U-Net (DenseNet121)",       (3, 2)),

        ("loss", "U-Net (DenseNet121)",       (4, 0)),
        ("cm",   "U-Net (DenseNet121)",       (4, 1)),
    ]

    letters = list(string.ascii_lowercase)
    cm_vmax = max(cm.max() for cm in STAGE3_CMS.values())

    acc_ylim = (0.40, 1.01)
    loss_ylim = (0.0, 1.50)

    for idx, (ptype, model_name, (r, c)) in enumerate(panel_specs):
        ax = fig.add_subplot(gs[r, c])
        panel_label = f"({letters[idx]})"

        if ptype == "acc":
            plot_accuracy_curve(
                ax,
                model_name,
                STAGE3_CURVES[model_name],
                panel_label=panel_label,
                ylim=acc_ylim
            )

        elif ptype == "loss":
            plot_loss_curve(
                ax,
                model_name,
                STAGE3_CURVES[model_name],
                panel_label=panel_label,
                ylim=loss_ylim
            )

        elif ptype == "cm":
            plot_confusion_matrix(
                ax,
                model_name,
                STAGE3_CMS[model_name],
                CLASS_ABBREV,
                panel_label=panel_label,
                vmax=cm_vmax,
                label_x=-0.32,
                tick_fontsize=12
            )

    # Celda libre: leyenda de abreviaturas de clase
    draw_class_legend(fig.add_subplot(gs[4, 2]), CLASS_LEGEND)

    place_headings(fig)
    check_overlaps(fig)
    save_figure(fig, FIGURE_BASENAME)
    plt.close(fig)


def check_overlaps(fig):
    """Falla si algún texto de la figura se superpone con otro."""
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    hidden = set()
    for ax in fig.axes:
        for axis, lim in ((ax.xaxis, ax.get_xlim()), (ax.yaxis, ax.get_ylim())):
            lo, hi = min(lim), max(lim)
            for loc, lab in zip(axis.get_majorticklocs(), axis.get_majorticklabels()):
                if not (lo - 1e-9 <= loc <= hi + 1e-9):
                    hidden.add(id(lab))   # marca fuera del rango: no se dibuja
    texts = [t for t in fig.findobj(plt.Text)
             if t.get_text().strip() and t.get_visible() and id(t) not in hidden]
    boxes = [(t, t.get_window_extent(r)) for t in texts]
    bad = []
    for i in range(len(boxes)):
        for j in range(i + 1, len(boxes)):
            a, A = boxes[i]
            b, B = boxes[j]
            if A.overlaps(B) and A.intersection(A, B).width > 1 and A.intersection(A, B).height > 1:
                bad.append((a.get_text(), b.get_text()))
    if bad:
        raise SystemExit("Textos superpuestos: %s" % bad)
    print("Sin textos superpuestos (%d textos revisados)." % len(texts))


# ============================================================
# MAIN
# ============================================================

def main():
    build_stage3_panel()

    print("\nProceso finalizado correctamente.")
    print(f"La figura fue guardada en: {OUTPUT_DIR.resolve()}")


if __name__ == "__main__":
    main()
