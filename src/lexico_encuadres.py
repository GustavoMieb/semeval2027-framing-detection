"""Léxico de encuadres por log-odds con prior informativo de Dirichlet (Monroe, Colaresi & Quinn, 2008).

Para cada uno de los 14 encuadres, estima qué palabras lo caracterizan frente al resto de párrafos, con la razón de
log-momios regularizada por un prior de Dirichlet (el conteo global del corpus). El estadístico z asociado ordena las
palabras. Se usa de dos maneras:
  1. INTERPRETACIÓN del fenómeno (CLI): imprime y guarda las palabras más características de cada encuadre.
  2. RASGOS para el clasificador clásico: `CaracterizadorLexico` ajusta el léxico SOLO con el entrenamiento y produce,
     por párrafo, 14 rasgos (la media del z de sus palabras en cada encuadre). Así se evita fuga al validar.

Técnica vista en clase: selección de rasgos léxicos por categoría, bolsa de palabras, regularización bayesiana.
Uso (interpretación): python src/lexico_encuadres.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cargador import ETIQUETAS, RAIZ_PROYECTO, cargar_corpus  # noqa: E402

MIN_DF = 3


def _logodds(conteo_grupo, conteo_resto):
    """z de log-momios con prior informativo de Dirichlet = conteos globales (Monroe et al. 2008)."""
    prior = conteo_grupo + conteo_resto                      # prior = corpus combinado
    ng, nr, a0 = conteo_grupo.sum(), conteo_resto.sum(), prior.sum()
    delta = (np.log((conteo_grupo + prior) / (ng + a0 - conteo_grupo - prior))
             - np.log((conteo_resto + prior) / (nr + a0 - conteo_resto - prior)))
    var = 1.0 / (conteo_grupo + prior) + 1.0 / (conteo_resto + prior)
    return delta / np.sqrt(var)


class CaracterizadorLexico:
    """Ajusta el léxico por log-odds con el entrenamiento y produce 14 rasgos por párrafo (media del z por encuadre)."""

    def __init__(self, min_df=MIN_DF):
        self.vec = CountVectorizer(lowercase=True, stop_words="english", min_df=min_df, token_pattern=r"[a-zA-Z]{3,}")

    def ajustar(self, textos, Y):
        X = self.vec.fit_transform(textos)
        C = np.asarray(X.sum(0)).ravel().astype(float)       # conteo por palabra (vocab del train)
        self.Z = np.zeros((X.shape[1], len(ETIQUETAS)))
        Xb = (X > 0).astype(float)                           # presencia por documento (para sumar por grupo)
        Xc = X.toarray().astype(float)
        for j in range(len(ETIQUETAS)):
            m = Y[:, j].astype(bool)
            if m.sum() == 0 or (~m).sum() == 0:
                continue
            cg = Xc[m].sum(0)
            self.Z[:, j] = _logodds(cg, C - cg)
        return self

    def transformar(self, textos):
        X = self.vec.transform(textos)
        pres = (X > 0).astype(float)
        n = np.asarray(pres.sum(1)).ravel()
        n[n == 0] = 1
        return (pres @ self.Z) / n[:, None]                  # media del z de las palabras presentes, por encuadre

    def top_palabras(self, k=15):
        vocab = np.array(self.vec.get_feature_names_out())
        return {ETIQUETAS[j]: list(vocab[np.argsort(-self.Z[:, j])[:k]]) for j in range(len(ETIQUETAS))}


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    d = cargar_corpus()
    etq = d[d.estado == "etiquetado"].reset_index(drop=True)   # solo párrafos con encuadre (interpretación)
    lex = CaracterizadorLexico().ajustar(etq.texto.tolist(), etq[ETIQUETAS].values)
    top = lex.top_palabras(15)
    print("Palabras más características de cada encuadre (log-odds con prior de Dirichlet; inglés, solo interpretación)\n")
    filas = []
    for e in ETIQUETAS:
        print(f"== {e}\n   {', '.join(top[e])}\n")
        filas.append({"encuadre": e, "palabras_top": ", ".join(top[e])})
    salida = RAIZ_PROYECTO / "resultados" / "lexico"
    salida.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(filas).to_csv(salida / "lexico_top_palabras.csv", index=False)
    # Guardar también la tabla z completa por si se grafica
    vocab = lex.vec.get_feature_names_out()
    pd.DataFrame(lex.Z, index=vocab, columns=ETIQUETAS).to_csv(salida / "lexico_z.csv")
    print("Escrito:", salida / "lexico_top_palabras.csv")


if __name__ == "__main__":
    main()
