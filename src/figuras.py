"""Figuras para el reporte y la presentación, a partir de resultados ya guardados (no entrena nada).

Salida: resultados/figuras/*.png (y .pdf para LaTeX). Paleta sobria, apta para daltonismo, etiquetas legibles.
Uso: python src/figuras.py
"""
import sys
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).resolve().parent))
from cargador import ETIQUETAS, RAIZ_PROYECTO, cargar_corpus  # noqa: E402
from informes import tabla_por_etiqueta  # noqa: E402

M = RAIZ_PROYECTO / "resultados"
SAL = M / "figuras"
AZUL, NARANJA, VERDE, GRIS = "#2c6fbb", "#e1812c", "#3a923a", "#7f7f7f"
plt.rcParams.update({"font.size": 11})


def guardar(fig, nombre):
    SAL.mkdir(parents=True, exist_ok=True)
    fig.savefig(SAL / f"{nombre}.png", dpi=150, bbox_inches="tight")
    fig.savefig(SAL / f"{nombre}.pdf", bbox_inches="tight")
    plt.close(fig)


def micro(path, **filtro):
    r = pd.read_csv(path)
    for k, v in filtro.items():
        r = r[r[k] == v]
    return r


def fig_comparacion():
    """Micro-F1 por método en A y B."""
    tf = micro(M / "tfidf" / "resumen.csv")
    lex = micro(M / "lexico" / "resumen.csv", variante="solo_lexico")
    emb = micro(M / "embeddings" / "resumen.csv", representacion="bge+mpnet")
    e5 = pd.read_csv(M / "multilingue" / "resumen_e5-base_w1.0.csv")
    metodos = ["TF-IDF", "Léxico\n(14 rasgos)", "Embeddings\nbge+mpnet", "e5 multi.\nsolo inglés", "e5 multi.\ninglés+todo"]
    A = [tf[tf.config == "A_todo_con_None"].micro_OOF.iloc[0],
         lex[lex.config == "A_todo_con_None"].micro_OOF.iloc[0],
         emb[emb.config == "A_todo_con_None"].micro_OOF.iloc[0],
         e5[(e5.config == "A_todo_con_None") & (e5.entrenamiento == "en")].micro_OOF.iloc[0],
         e5[(e5.config == "A_todo_con_None") & (e5.entrenamiento == "en+todo")].micro_OOF.iloc[0]]
    B = [tf[tf.config == "B_solo_etiquetados"].micro_OOF.iloc[0],
         lex[lex.config == "B_solo_etiquetados"].micro_OOF.iloc[0],
         emb[emb.config == "B_solo_etiquetados"].micro_OOF.iloc[0],
         e5[(e5.config == "B_solo_etiquetados") & (e5.entrenamiento == "en")].micro_OOF.iloc[0],
         e5[(e5.config == "B_solo_etiquetados") & (e5.entrenamiento == "en+todo")].micro_OOF.iloc[0]]
    x = np.arange(len(metodos)); w = 0.38
    fig, ax = plt.subplots(figsize=(8.2, 4.2))
    ax.bar(x - w / 2, A, w, label="A (con None, 1288 párr.)", color=AZUL)
    ax.bar(x + w / 2, B, w, label="B (solo etiquetados, 1030)", color=NARANJA)
    ax.axhline(0.17, ls="--", c=GRIS, lw=1); ax.text(len(metodos) - 1.1, 0.178, "piso trivial (A)", color=GRIS, fontsize=9)
    for i, (a, b) in enumerate(zip(A, B)):
        ax.text(i - w / 2, a + 0.004, f"{a:.3f}", ha="center", fontsize=8)
        ax.text(i + w / 2, b + 0.004, f"{b:.3f}", ha="center", fontsize=8)
    ax.set_xticks(x); ax.set_xticklabels(metodos); ax.set_ylabel("micro-F1 (fuera de pliegue)")
    ax.set_ylim(0, 0.52); ax.set_title("Comparación de métodos (validación por noticia, scorer oficial)")
    ax.legend(loc="upper left"); ax.spines[["top", "right"]].set_visible(False)
    guardar(fig, "comparacion_metodos")


def fig_multilingue():
    """Micro-F1 según cuántos datos de otros idiomas se añaden."""
    e5 = pd.read_csv(M / "multilingue" / "resumen_e5-base_w1.0.csv")
    orden = ["en", "en+oct", "en+todo"]; etiq = ["solo inglés\n(1288)", "+ BG, PT\n(≈3.5k)", "+ todos los\nidiomas (≈9k)"]
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    for cfg, col, nom in (("A_todo_con_None", AZUL, "A (con None)"), ("B_solo_etiquetados", NARANJA, "B (etiquetados)")):
        y = [e5[(e5.config == cfg) & (e5.entrenamiento == o)].micro_OOF.iloc[0] for o in orden]
        ax.plot(etiq, y, "o-", color=col, label=nom, lw=2, ms=7)
        for xi, yi in zip(etiq, y):
            ax.text(xi, yi + 0.004, f"{yi:.3f}", ha="center", fontsize=9, color=col)
    ax.set_ylabel("micro-F1 en inglés (fuera de pliegue)"); ax.set_ylim(0.32, 0.48)
    ax.set_title("Más datos multilingües → mejor detección en inglés\n(e5 multilingüe + regresión logística)")
    ax.legend(); ax.spines[["top", "right"]].set_visible(False)
    guardar(fig, "curva_multilingue")


def fig_por_etiqueta():
    """F1 por etiqueta: TF-IDF vs mejor modelo (e5 inglés+todo), ordenado por soporte."""
    tf = tabla_por_etiqueta(M / "tfidf" / "A_todo_con_None_predicciones_OOF.csv")
    e5 = tabla_por_etiqueta(M / "multilingue" / "A_todo_con_None_en_todo_e5-base_w1.0_OOF.csv")
    orden = tf.soporte.sort_values().index
    y = np.arange(len(orden)); h = 0.38
    fig, ax = plt.subplots(figsize=(8.4, 6))
    ax.barh(y + h / 2, tf.loc[orden, "F1"], h, label="TF-IDF", color=GRIS)
    ax.barh(y - h / 2, e5.loc[orden, "F1"], h, label="e5 multi. inglés+todo", color=VERDE)
    etq = [f"{e}  (n={int(tf.loc[e,'soporte'])})" for e in orden]
    ax.set_yticks(y); ax.set_yticklabels(etq, fontsize=9); ax.set_xlabel("F1 por etiqueta (configuración A)")
    ax.set_title("Desempeño por encuadre (ordenado por frecuencia)")
    ax.legend(loc="lower right"); ax.spines[["top", "right"]].set_visible(False)
    guardar(fig, "f1_por_etiqueta")


def fig_sobreprediccion():
    """Veces predicha vs soporte real por etiqueta (TF-IDF), para mostrar la sobrepredicción de las frecuentes."""
    tf = tabla_por_etiqueta(M / "tfidf" / "A_todo_con_None_predicciones_OOF.csv").sort_values("soporte")
    y = np.arange(len(tf)); h = 0.38
    fig, ax = plt.subplots(figsize=(8.4, 6))
    ax.barh(y + h / 2, tf.soporte, h, label="veces que aparece (gold)", color=AZUL)
    ax.barh(y - h / 2, tf.predicha, h, label="veces predicha", color=NARANJA)
    ax.set_yticks(y); ax.set_yticklabels(tf.index, fontsize=9); ax.set_xlabel("conteo (configuración A)")
    ax.set_title("TF-IDF sobrepredice las etiquetas frecuentes")
    ax.legend(loc="lower right"); ax.spines[["top", "right"]].set_visible(False)
    guardar(fig, "sobreprediccion_tfidf")


def fig_macro_lexico():
    """macro-F1 de las 14 etiquetas: el léxico ayuda a las raras."""
    lex = pd.read_csv(M / "lexico" / "resumen.csv")
    tf = micro(M / "tfidf" / "resumen.csv")
    cfgs = ["A_todo_con_None", "B_solo_etiquetados"]; nom = ["A (con None)", "B (etiquetados)"]
    met = ["TF-IDF", "TF-IDF+léxico", "solo léxico"]
    vals = {m: [] for m in met}
    for cfg in cfgs:
        vals["TF-IDF"].append(tf[tf.config == cfg].macro14_OOF.iloc[0])
        vals["TF-IDF+léxico"].append(lex[(lex.config == cfg) & (lex.variante == "tfidf+lexico")].macro14_OOF.iloc[0])
        vals["solo léxico"].append(lex[(lex.config == cfg) & (lex.variante == "solo_lexico")].macro14_OOF.iloc[0])
    x = np.arange(len(cfgs)); w = 0.26
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    for i, (m, c) in enumerate(zip(met, (GRIS, AZUL, VERDE))):
        ax.bar(x + (i - 1) * w, vals[m], w, label=m, color=c)
        for xi, v in zip(x, vals[m]):
            ax.text(xi + (i - 1) * w, v + 0.003, f"{v:.3f}", ha="center", fontsize=8)
    ax.set_xticks(x); ax.set_xticklabels(nom); ax.set_ylabel("macro-F1 de las 14 etiquetas")
    ax.set_ylim(0, 0.37); ax.set_title("El léxico de encuadres mejora las etiquetas raras (macro-F1)")
    ax.legend(); ax.spines[["top", "right"]].set_visible(False)
    guardar(fig, "macro_lexico")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    for f in (fig_comparacion, fig_multilingue, fig_por_etiqueta, fig_sobreprediccion, fig_macro_lexico):
        f(); print("figura:", f.__name__)
    print("Figuras en", SAL)
