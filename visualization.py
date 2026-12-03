"""Gráficas Matplotlib reutilizables (entrenamiento, matrices de confusión, comparativa, app)."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

from config import LABELS

SURFACE = "#fcfcfb"
TEXT = "#0b0b0b"
TEXT_2 = "#52514e"
GRID = "#e4e3df"
SERIE = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300"]
# Colores fijos por clase (siempre el mismo color para la misma clase)
COLOR_CLASE = {"Negativo": "#eb6834", "Neutro": "#8a8984", "Positivo": "#2a78d6"}
AZULES = LinearSegmentedColormap.from_list("azules", ["#f4f8fd", "#9ec5f4", "#3987e5", "#1c5cab", "#0d366b"])

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "axes.edgecolor": GRID, "axes.labelcolor": TEXT_2, "xtick.color": TEXT_2, "ytick.color": TEXT_2,
    "text.color": TEXT, "axes.titleweight": "bold", "axes.titlesize": 12, "font.size": 10,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
})


def curvas_entrenamiento(historial, titulo, ruta):
    ep = [h["epoch"] for h in historial]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 3.8))
    a1.plot(ep, [h["train_loss"] for h in historial], color=SERIE[0], lw=2, marker="o", ms=5, label="Train")
    a1.plot(ep, [h["val_loss"] for h in historial], color=SERIE[1], lw=2, marker="o", ms=5, label="Validación")
    a1.set(title="Pérdida (CrossEntropy)", xlabel="Época")
    a1.legend(frameon=False)
    a2.plot(ep, [h["val_f1_macro"] for h in historial], color=SERIE[2], lw=2, marker="o", ms=5, label="F1 macro (val)")
    a2.plot(ep, [h["val_acc"] for h in historial], color=SERIE[3], lw=2, marker="o", ms=5, label="Accuracy (val)")
    mejor = max(historial, key=lambda h: h["val_f1_macro"])
    a2.axvline(mejor["epoch"], color=TEXT_2, ls="--", lw=1)
    a2.annotate(f"mejor época: {mejor['epoch']}", (mejor["epoch"], mejor["val_f1_macro"]),
                xytext=(6, -14), textcoords="offset points", color=TEXT_2, fontsize=9)
    a2.set(title="Métricas en validación", xlabel="Época")
    a2.legend(frameon=False, loc="lower right")
    fig.suptitle(titulo, fontweight="bold")
    fig.tight_layout()
    fig.savefig(ruta, dpi=130)
    plt.close(fig)


def matriz_confusion(cm, titulo, ruta):
    cm = np.asarray(cm)
    norm = cm / cm.sum(axis=1, keepdims=True).clip(min=1)
    fig, ax = plt.subplots(figsize=(4.8, 4.2))
    ax.grid(False)
    ax.imshow(norm, cmap=AZULES, vmin=0, vmax=1)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            color = "white" if norm[i, j] > 0.55 else TEXT
            ax.text(j, i, f"{cm[i, j]}\n{norm[i, j]:.0%}", ha="center", va="center", color=color, fontsize=10)
    ax.set_xticks(range(len(LABELS)), LABELS)
    ax.set_yticks(range(len(LABELS)), LABELS)
    ax.set(xlabel="Predicción", ylabel="Real", title=titulo)
    for s in ax.spines.values():
        s.set_visible(False)
    fig.tight_layout()
    fig.savefig(ruta, dpi=130)
    plt.close(fig)


def comparativa(df, ruta):
    """df con columnas: experimento, f1_macro_test, f1_neutro_test, inferencia_ms_100."""
    df = df.sort_values("f1_macro_test")
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 0.6 * len(df) + 1.8), sharey=True)
    y = np.arange(len(df))
    h = 0.38
    a1.barh(y + h / 2, df["f1_macro_test"], h, color=SERIE[0], label="F1 macro")
    a1.barh(y - h / 2, df["f1_neutro_test"], h, color=SERIE[1], label="F1 Neutro")
    for yi, v in zip(y, df["f1_macro_test"]):
        a1.text(v + 0.005, yi + h / 2, f"{v:.3f}", va="center", fontsize=9, color=TEXT)
    a1.set_yticks(y, df["experimento"])
    a1.set_xlim(0, 1)
    a1.set_title("Calidad en test (más es mejor)")
    a1.legend(frameon=False, loc="lower right")
    a1.grid(axis="y", visible=False)
    a2.barh(y, df["inferencia_ms_100"], 0.5, color=SERIE[2])
    for yi, v in zip(y, df["inferencia_ms_100"]):
        a2.text(v, yi, f" {v:,.0f} ms", va="center", fontsize=9, color=TEXT)
    a2.set_title("Inferencia: ms por 100 reseñas en CPU (menos es mejor)")
    a2.set_xlim(0, df["inferencia_ms_100"].max() * 1.25)
    a2.grid(axis="y", visible=False)
    fig.tight_layout()
    fig.savefig(ruta, dpi=130)
    plt.close(fig)


def reparto_clases(conteos: dict):
    """Barras del número de reseñas por clase (para la app)."""
    fig, ax = plt.subplots(figsize=(5.5, 3.2))
    nombres = list(conteos)
    vals = [conteos[n] for n in nombres]
    ax.bar(nombres, vals, color=[COLOR_CLASE[n] for n in nombres], width=0.55)
    total = max(sum(vals), 1)
    for i, v in enumerate(vals):
        ax.text(i, v, f"{v} ({v / total:.0%})", ha="center", va="bottom", fontsize=9)
    ax.set_ylabel("Reseñas")
    ax.grid(axis="x", visible=False)
    ax.set_ylim(0, max(vals + [1]) * 1.2)
    fig.tight_layout()
    return fig
