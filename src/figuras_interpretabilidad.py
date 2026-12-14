"""Figuras de interpretabilidad para la presentación (abrir la ``caja negra'').

Genera:
  1. fig_explicacion_local.pdf  -> explica UNA predicción: los 14 rasgos del léxico de un párrafo real.
  2. fig_pesos_lr.pdf           -> la regresión logística explicándose: matriz de pesos rasgo->etiqueta (14x14).
  3. fig_mapa_idiomas.pdf       -> proyección 2D de e5: los idiomas se MEZCLAN (por qué transferir funciona).
  4. fig_mapa_encuadres.pdf     -> proyección 2D de e5 (inglés): ¿los encuadres forman grupos?
Además imprime candidatos de VECINO TRANSLINGÜE (párrafo inglés -> vecino en otro idioma, mismo encuadre).
Uso: python src/figuras_interpretabilidad.py
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.manifold import TSNE

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ / "src"))
from cargador import ETIQUETAS, cargar_corpus  # noqa: E402
from lexico_encuadres import CaracterizadorLexico  # noqa: E402

FIG = RAIZ / "presentacion" / "figuras"
PETROLEO, NARANJA, TINTA, GRIS = "#23575A", "#E1812C", "#222222", "#F3F1EC"
CORTO = {"Economic": "Economic", "Capacity_and_resources": "Capacity", "Morality": "Morality",
         "Fairness_and_equality": "Fairness", "Legality_Constitutionality_and_jurisprudence": "Legality",
         "Policy_prescription_and_evaluation": "Policy", "Crime_and_punishment": "Crime",
         "Security_and_defense": "Security", "Health_and_safety": "Health", "Quality_of_life": "Quality of life",
         "Cultural_identity": "Cultural id.", "Public_opinion": "Public opinion", "Political": "Political",
         "External_regulation_and_reputation": "External reg."}
CORTOS = [CORTO[e] for e in ETIQUETAS]


def cargar_lexico_ingles():
    d = cargar_corpus()
    etq = d[d.estado == "etiquetado"].reset_index(drop=True)
    lex = CaracterizadorLexico().ajustar(etq.texto.tolist(), etq[ETIQUETAS].values)
    return d, etq, lex


def fig1_explicacion_local(etq, lex):
    X = lex.transformar(etq.texto.tolist())            # (n,14) rasgos interpretables
    # Ejemplo REAL, sin filtrar por tema: párrafo corto de una sola etiqueta cuyo rasgo top == su etiqueta.
    cand = None
    for i, r in etq.iterrows():
        if len(r.etiquetas) == 1 and 60 <= len(r.texto) <= 180:
            j = ETIQUETAS.index(r.etiquetas[0])
            if X[i].argmax() == j and X[i, j] > 0.6:
                cand = (i, j, r.texto, r.etiquetas[0]); break
    if cand is None:   # respaldo: cualquiera nítido
        for i, r in etq.iterrows():
            if len(r.etiquetas) == 1 and 60 <= len(r.texto) <= 180:
                j = ETIQUETAS.index(r.etiquetas[0])
                if X[i].argmax() == j:
                    cand = (i, j, r.texto, r.etiquetas[0]); break
    i, j, texto, etiqueta = cand
    v = X[i]
    orden = np.argsort(v)
    colores = [NARANJA if k == j else PETROLEO for k in orden]
    fig, ax = plt.subplots(figsize=(9, 5.2)); fig.patch.set_facecolor(GRIS); ax.set_facecolor(GRIS)
    ax.barh(range(14), v[orden], color=colores)
    ax.set_yticks(range(14)); ax.set_yticklabels([CORTOS[k] for k in orden], fontsize=9, color=TINTA)
    ax.set_xlabel("Rasgo del léxico (media de z de las palabras del párrafo)", fontsize=9, color=TINTA)
    ax.set_title(f"El modelo ve este párrafo cargado de vocabulario de «{CORTO[etiqueta]}»",
                 fontsize=11, color=PETROLEO, fontweight="bold")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.tick_params(length=0)
    fig.tight_layout(); fig.savefig(FIG / "fig_explicacion_local.pdf", facecolor=GRIS, bbox_inches="tight")
    print("Ejemplo explicación local -> etiqueta:", etiqueta)
    print("  texto:", texto.replace("\n", " ")[:180])
    print("  rasgo top:", CORTOS[v.argmax()], "valor %.2f" % v.max())
    plt.close(fig)


def fig2_pesos_lr(etq, lex):
    X = lex.transformar(etq.texto.tolist()); Y = etq[ETIQUETAS].values
    W = np.zeros((14, 14))
    for j in range(14):
        if Y[:, j].sum() == 0:
            continue
        W[j] = LogisticRegression(C=1.0, class_weight="balanced", max_iter=2000).fit(X, Y[:, j]).coef_[0]
    lim = np.abs(W).max()
    fig, ax = plt.subplots(figsize=(8.5, 7.2)); fig.patch.set_facecolor(GRIS)
    im = ax.imshow(W, cmap="RdBu_r", vmin=-lim, vmax=lim)
    ax.set_xticks(range(14)); ax.set_xticklabels(CORTOS, rotation=55, ha="right", fontsize=8, color=TINTA)
    ax.set_yticks(range(14)); ax.set_yticklabels(CORTOS, fontsize=8, color=TINTA)
    ax.set_xlabel("Rasgo del léxico (entrada)", fontsize=9, color=TINTA)
    ax.set_ylabel("Etiqueta predicha (salida)", fontsize=9, color=TINTA)
    ax.set_title("La regresión logística explicándose: peso rasgo → etiqueta",
                 fontsize=11, color=PETROLEO, fontweight="bold")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    # marcar la diagonal (rasgo propio -> su etiqueta)
    for k in range(14):
        ax.add_patch(plt.Rectangle((k - 0.5, k - 0.5), 1, 1, fill=False, edgecolor="black", lw=1.2))
    fig.tight_layout(); fig.savefig(FIG / "fig_pesos_lr.pdf", facecolor=GRIS, bbox_inches="tight")
    diag = np.diag(W)
    print("Peso diagonal medio (rasgo propio -> su etiqueta): %.2f ; #diagonales que son el máximo de su fila: %d/14"
          % (diag.mean(), sum(W[k].argmax() == k for k in range(14))))
    plt.close(fig)


def _dom(Y):
    """Etiqueta dominante (primera) o None."""
    out = []
    for fila in Y:
        idx = np.where(fila == 1)[0]
        out.append(ETIQUETAS[idx[0]] if len(idx) else "None")
    return np.array(out)


def embeddings_y_vecinos():
    d = cargar_corpus()
    corpus = pd.read_csv(RAIZ / "resultados" / "colab" / "corpus.csv")
    df = d.merge(corpus[["doc_id", "inicio", "fin"]], on=["doc_id", "inicio", "fin"], how="right")
    Ee = np.load(RAIZ / "resultados" / "multilingue" / "emb_e5-base_en.npy")
    Em = np.load(RAIZ / "resultados" / "multilingue" / "emb_e5-base_multi.npy")
    mu = pd.read_csv(RAIZ / "resultados" / "multilingue" / "corpus_multi.csv")
    assert len(Ee) == len(df) and len(Em) == len(mu)
    # normalizar para coseno
    En = Ee / np.linalg.norm(Ee, axis=1, keepdims=True)
    Mn = Em / np.linalg.norm(Em, axis=1, keepdims=True)
    print("\n=== VECINOS TRANSLINGÜES (párrafo inglés -> vecino en otro idioma, mismo encuadre) ===")
    hallados = 0
    for i, r in df.iterrows():
        if hallados >= 8 or len(r.etiquetas) != 1 or not (50 <= len(r.texto) <= 160):
            continue
        sims = Mn @ En[i]
        k = int(sims.argmax())
        rk = mu.iloc[k]
        comparte = int(rk[r.etiquetas[0]]) == 1
        if comparte and 40 <= len(str(rk.texto)) <= 170:
            hallados += 1
            print(f"[{r.etiquetas[0]}] sim={sims[k]:.2f}  EN: {r.texto.replace(chr(10),' ')[:120]}")
            print(f"     {rk.idioma}: {str(rk.texto).replace(chr(10),' ')[:120]}")
    return df, Ee, mu, Em


def fig3_4_mapas(df, Ee, mu, Em):
    # (3) idiomas se mezclan: inglés + muestra multilingüe
    rng = np.random.default_rng(2718)
    idx_m = rng.choice(len(mu), size=min(1800, len(mu)), replace=False)
    Xall = np.vstack([Ee, Em[idx_m]])
    lang = np.array(["EN"] * len(Ee) + list(mu.iloc[idx_m].idioma.values))
    Z = TSNE(n_components=2, perplexity=30, init="pca", random_state=2718).fit_transform(
        PCA(n_components=50, random_state=2718).fit_transform(Xall))
    fig, ax = plt.subplots(figsize=(8.5, 6.5)); fig.patch.set_facecolor(GRIS); ax.set_facecolor(GRIS)
    otros = lang != "EN"
    ax.scatter(Z[otros, 0], Z[otros, 1], s=6, c="#BFC7C2", alpha=0.6, label="Otros idiomas")
    ax.scatter(Z[~otros, 0], Z[~otros, 1], s=8, c=NARANJA, alpha=0.8, label="Inglés")
    ax.set_title("Un mismo espacio: inglés y otros idiomas se mezclan (e5)",
                 fontsize=11, color=PETROLEO, fontweight="bold")
    ax.legend(loc="best", fontsize=9); ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)
    fig.tight_layout(); fig.savefig(FIG / "fig_mapa_idiomas.pdf", facecolor=GRIS, bbox_inches="tight")
    plt.close(fig)

    # (4) encuadres (solo inglés): ¿forman grupos? colorear 4 encuadres nítidos vs resto
    dom = _dom(df[ETIQUETAS].values)
    Zen = TSNE(n_components=2, perplexity=30, init="pca", random_state=2718).fit_transform(
        PCA(n_components=50, random_state=2718).fit_transform(Ee))
    foco = {"Economic": NARANJA, "Legality_Constitutionality_and_jurisprudence": PETROLEO,
            "Health_and_safety": "#7A9E3B", "Security_and_defense": "#9B4DA1"}
    fig, ax = plt.subplots(figsize=(8.5, 6.5)); fig.patch.set_facecolor(GRIS); ax.set_facecolor(GRIS)
    resto = ~np.isin(dom, list(foco))
    ax.scatter(Zen[resto, 0], Zen[resto, 1], s=6, c="#D8D5CE", alpha=0.6, label="Otros")
    for e, c in foco.items():
        m = dom == e
        ax.scatter(Zen[m, 0], Zen[m, 1], s=12, c=c, alpha=0.85, label=CORTO[e])
    ax.set_title("¿Qué capturan los embeddings? Encuadres con vocabulario propio se agrupan",
                 fontsize=11, color=PETROLEO, fontweight="bold")
    ax.legend(loc="best", fontsize=8, ncol=2); ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)
    fig.tight_layout(); fig.savefig(FIG / "fig_mapa_encuadres.pdf", facecolor=GRIS, bbox_inches="tight")
    plt.close(fig)
    print("\nMapas 2D escritos.")


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    d, etq, lex = cargar_lexico_ingles()
    fig1_explicacion_local(etq, lex)
    fig2_pesos_lr(etq, lex)
    df, Ee, mu, Em = embeddings_y_vecinos()
    fig3_4_mapas(df, Ee, mu, Em)
    print("\nFiguras en", FIG)


if __name__ == "__main__":
    main()
