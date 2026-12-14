"""Candidatos a versiones de la misma noticia entre el inglés y los idiomas extra (paso de revisión acotada).

CRITERIO DE EQUIVALENCIA (fijado antes de mirar ninguna métrica de F1):
  Un par (párrafo inglés, párrafo extra) es *equivalente* si el párrafo extra transmite el mismo contenido específico que el
  inglés (mismos hechos concretos: cifras, nombres, lugares, fechas, citas), es decir, es una traducción o una paráfrasis
  cercana. Compartir tema o acontecimiento general NO basta. Un par de noticias es equivalente si al menos un par de sus
  párrafos lo es. El juicio es manual (lectura del par); aquí solo se generan candidatos con tres señales:
    1) similitud coseno de embeddings e5 multilingües (párrafo a párrafo),
    2) cifras de ≥ 2 dígitos compartidas,
    3) palabras capitalizadas (alfabeto latino, ≥ 4 letras) compartidas.
Uso: python src/solapamientos.py   (escribe resultados/multilingue/solapamientos_candidatos.csv)
"""
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

RAIZ = Path(__file__).resolve().parent.parent
UMBRAL_CAND = 0.84   # umbral laxo para generar candidatos (no es criterio de equivalencia)


def cifras(t):
    return set(re.findall(r"\d{2,}", t.replace(".", "").replace(",", "")))


def capitalizadas(t):
    return set(re.findall(r"\b[A-ZÀ-Ý][a-zà-ÿ]{3,}\b", t))


def main():
    en = pd.read_csv(RAIZ / "resultados" / "colab" / "datos_finetune.csv")
    en = en[en.idioma == "EN"].reset_index(drop=True)
    mu = pd.read_csv(RAIZ / "resultados" / "multilingue" / "corpus_multi.csv")
    Ee = np.load(RAIZ / "resultados" / "multilingue" / "emb_e5-base_en.npy")
    Em = np.load(RAIZ / "resultados" / "multilingue" / "emb_e5-base_multi.npy")
    assert len(en) == len(Ee) and len(mu) == len(Em)
    S = Ee @ Em.T
    ii, jj = np.where(S >= UMBRAL_CAND)
    filas = []
    for i, j in zip(ii, jj):
        a, b = en.texto[i], mu.texto[j]
        filas.append({"i_en": i, "j_extra": j, "sim": float(S[i, j]), "pliegue_en": int(en.pliegue[i]),
                      "doc_en": en.doc_id[i], "fuente_extra": mu.fuente[j], "doc_extra": mu.doc_id[j],
                      "cifras_comunes": len(cifras(a) & cifras(b)), "capitalizadas_comunes": len(capitalizadas(a) & capitalizadas(b)),
                      "texto_en": a, "texto_extra": b})
    c = pd.DataFrame(filas).sort_values("sim", ascending=False)
    c.to_csv(RAIZ / "resultados" / "multilingue" / "solapamientos_candidatos.csv", index=False)
    print(f"Pares de párrafos con similitud ≥ {UMBRAL_CAND}: {len(c)} | párrafos ingleses involucrados: {c.i_en.nunique()}")
    print("Con ≥1 cifra común:", int((c.cifras_comunes > 0).sum()), "| con ≥1 capitalizada común:", int((c.capitalizadas_comunes > 0).sum()),
          "| con ambas:", int(((c.cifras_comunes > 0) & (c.capitalizadas_comunes > 0)).sum()))
    # Agregación a nivel de noticias
    g = c.groupby(["doc_en", "fuente_extra", "doc_extra"]).agg(
        pares=("sim", "size"), max_sim=("sim", "max"), cifras=("cifras_comunes", "sum"), capit=("capitalizadas_comunes", "sum")
    ).sort_values(["pares", "max_sim"], ascending=False)
    print("\nPares de noticias con más párrafos candidatos (top 15):")
    print(g.head(15).round(3).to_string())
    return c


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
