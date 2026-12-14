"""Más interpretabilidad: (1) explicar el modelo ganador (e5) por vecinos, (2) matrices de confusión y
co-ocurrencia de encuadres, (3) palabras que dispararon un error concreto.

Genera:
  fig_confusion.pdf      -> P(predice b | el gold tiene a): qué encuadre se predice en lugar de cuál.
  fig_coocurrencia.pdf   -> P(el gold tiene b | tiene a): cuánto conviven de verdad las etiquetas.
Imprime candidatos de VECINOS e5 (párrafo inglés -> sus vecinos ingleses, mismo encuadre) y las palabras
del párrafo de error con su z hacia Crime vs Legality.
Uso: python src/figuras_interpretabilidad2.py
"""
import re
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ / "src"))
from cargador import ETIQUETAS, cargar_corpus  # noqa: E402

FIG = RAIZ / "presentacion" / "figuras"
PETROLEO, NARANJA, TINTA, GRIS = "#23575A", "#E1812C", "#222222", "#F3F1EC"
CORTO = {"Economic": "Economic", "Capacity_and_resources": "Capacity", "Morality": "Morality",
         "Fairness_and_equality": "Fairness", "Legality_Constitutionality_and_jurisprudence": "Legality",
         "Policy_prescription_and_evaluation": "Policy", "Crime_and_punishment": "Crime",
         "Security_and_defense": "Security", "Health_and_safety": "Health", "Quality_of_life": "Quality",
         "Cultural_identity": "Cultural", "Public_opinion": "Public op.", "Political": "Political",
         "External_regulation_and_reputation": "External"}
CORTOS = [CORTO[e] for e in ETIQUETAS]


def _heat(M, titulo, salida, cmap="Oranges"):
    fig, ax = plt.subplots(figsize=(8.6, 7.2)); fig.patch.set_facecolor(GRIS)
    im = ax.imshow(M, cmap=cmap, vmin=0, vmax=np.nanmax(M))
    ax.set_xticks(range(14)); ax.set_xticklabels(CORTOS, rotation=55, ha="right", fontsize=8, color=TINTA)
    ax.set_yticks(range(14)); ax.set_yticklabels(CORTOS, fontsize=8, color=TINTA)
    ax.set_title(titulo, fontsize=11, color=PETROLEO, fontweight="bold")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    for k in range(14):
        ax.add_patch(plt.Rectangle((k - 0.5, k - 0.5), 1, 1, fill=False, edgecolor="#444", lw=1.0))
    fig.tight_layout(); fig.savefig(salida, facecolor=GRIS, bbox_inches="tight"); plt.close(fig)


def matrices():
    d = cargar_corpus()
    oof = pd.read_csv(RAIZ / "resultados" / "tfidf" / "A_todo_con_None_predicciones_OOF.csv")
    m = oof.merge(d[["doc_id", "inicio", "fin"] + ETIQUETAS], on=["doc_id", "inicio", "fin"])
    G = m[ETIQUETAS].values.astype(float)
    P = m[["pred_" + e for e in ETIQUETAS]].values.astype(float)
    sop = G.sum(0)
    S = np.zeros((14, 14)); O = np.zeros((14, 14))
    for a in range(14):
        if sop[a] == 0:
            continue
        S[a] = (G[:, a] @ P) / sop[a]          # P(predice b | gold tiene a)
        O[a] = (G[:, a] @ G) / sop[a]          # P(gold tiene b | gold tiene a)
    So = S.copy(); np.fill_diagonal(So, np.nan)  # resaltar lo que NO es la diagonal
    _heat(np.where(np.isnan(So), 0, So), "Confusión: cuando el gold es X, ¿qué predice el modelo? (TF-IDF)",
          FIG / "fig_confusion.pdf", cmap="Oranges")
    Oo = O.copy(); np.fill_diagonal(Oo, np.nan)
    _heat(np.where(np.isnan(Oo), 0, Oo), "Co-ocurrencia real: cuando el gold es X, ¿qué otra etiqueta trae?",
          FIG / "fig_coocurrencia.pdf", cmap="Greens")
    # imprimir top confusiones off-diagonal
    print("=== Top confusiones (gold -> predicho, prob) ===")
    pares = [(ETIQUETAS[a], ETIQUETAS[b], So[a, b]) for a in range(14) for b in range(14) if a != b]
    for ga, pb, v in sorted(pares, key=lambda x: -x[2])[:8]:
        print(f"  gold {CORTO[ga]:10s} -> predice {CORTO[pb]:10s}: {v:.2f}")


def vecinos_e5():
    d = cargar_corpus()
    corpus = pd.read_csv(RAIZ / "resultados" / "colab" / "corpus.csv")
    df = d.merge(corpus[["doc_id", "inicio", "fin"]], on=["doc_id", "inicio", "fin"], how="right").reset_index(drop=True)
    E = np.load(RAIZ / "resultados" / "multilingue" / "emb_e5-base_en.npy")
    En = E / np.linalg.norm(E, axis=1, keepdims=True)
    S = En @ En.T; np.fill_diagonal(S, -1)
    print("\n=== VECINOS e5 (párrafo inglés -> sus vecinos ingleses) ===")
    hall = 0
    for i, r in df.iterrows():
        if hall >= 6 or len(r.etiquetas) != 1 or not (50 <= len(r.texto) <= 150):
            continue
        vec = np.argsort(-S[i])[:4]
        fr = [df.iloc[k].etiquetas for k in vec]
        comparten = sum(1 for f in fr if r.etiquetas[0] in f)
        if comparten >= 3:
            hall += 1
            print(f"[{r.etiquetas[0]}] {r.texto.replace(chr(10),' ')[:110]}")
            for k in vec:
                rk = df.iloc[k]
                print(f"    sim {S[i,k]:.2f} [{','.join(CORTO.get(e,e) for e in rk.etiquetas) or 'None'}] {str(rk.texto).replace(chr(10),' ')[:95]}")


def palabras_error():
    z = pd.read_csv(RAIZ / "resultados" / "lexico" / "lexico_z.csv", index_col=0)
    d = cargar_corpus()
    txt = d[d.texto.str.contains("arrested by Israel", case=False, na=False)].iloc[0].texto
    pal = [w for w in set(re.findall(r"[a-zA-Z]{3,}", txt.lower())) if w in z.index]
    cr, le = "Crime_and_punishment", "Legality_Constitutionality_and_jurisprudence"
    tabla = pd.DataFrame({"palabra": pal, "z_Crime": z.loc[pal, cr].values, "z_Legality": z.loc[pal, le].values})
    print("\n=== Palabras del párrafo de error: z hacia Crime vs Legality ===")
    print(tabla.sort_values("z_Crime", ascending=False).head(8).to_string(index=False))


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    matrices()
    vecinos_e5()
    palabras_error()
    print("\nFiguras en", FIG)


if __name__ == "__main__":
    main()
