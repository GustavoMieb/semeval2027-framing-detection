"""Entrena y guarda los modelos finales (sin conjunto de prueba): se usan TODOS los datos de entrenamiento permitidos.

Guarda en modelo_final/:
  - e5_multilingue.joblib : mejor modelo. 14 regresiones logísticas sobre embeddings `multilingual-e5-base`, entrenadas con
    inglés + todos los idiomas. C y umbral global elegidos por validación interna por noticia (GroupKFold 3, scorer, config A).
  - tfidf_interpretable.joblib : modelo clásico explicable. TfidfVectorizer + 14 regresiones logísticas (solo inglés etiquetado),
    con el léxico de encuadres para inspección. Umbral y C por la misma validación interna.
  - metadata.json : orden de etiquetas, modelo de embeddings, parámetros de codificación, C y umbral de cada modelo.
El procedimiento de selección NO usa datos de prueba. Uso: python src/entrenar_final.py
"""
import json
import sys
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).resolve().parent))
from cargador import ETIQUETAS, RAIZ_PROYECTO  # noqa: E402
from tfidf_cv import puntuar, GRID_C, GRID_UMBRAL  # noqa: E402
from tfidf_mejoras import preparar  # noqa: E402
from lexico_encuadres import CaracterizadorLexico  # noqa: E402

DIRM = RAIZ_PROYECTO / "resultados" / "multilingue"
SALIDA = RAIZ_PROYECTO / "modelo_final"
ENCODER = "intfloat/multilingual-e5-base"
PREFIJO, MAX_LEN = "query: ", 256


def _lr(C):
    return LogisticRegression(C=C, class_weight="balanced", max_iter=2000)


def probas_emb(Xtr, Ytr, Xte, C):
    P = np.zeros((Xte.shape[0], Ytr.shape[1]))
    for j in range(Ytr.shape[1]):
        if Ytr[:, j].sum():
            P[:, j] = _lr(C).fit(Xtr, Ytr[:, j]).predict_proba(Xte)[:, 1]
    return P


def elegir_emb(Xen, Yen, grupo, den, Xx, Yx):
    """C y umbral por validación interna por noticia (inglés), con los extras siempre en el entrenamiento (config A)."""
    oof = {C: np.zeros(Yen.shape) for C in GRID_C}
    for itr, ite in GroupKFold(3).split(Xen, groups=grupo):
        X = np.vstack([Xen[itr], Xx]); Y = np.vstack([Yen[itr], Yx])
        for C in GRID_C:
            oof[C][ite] = probas_emb(X, Y, Xen[ite], C)
    mejor = (-1, None, None)
    for C in GRID_C:
        for u in GRID_UMBRAL:
            m = puntuar(den, (oof[C] >= u).astype(int))[0]
            if m > mejor[0]:
                mejor = (m, C, float(u))
    return mejor[1], mejor[2]


def entrenar_e5(df):
    Ee = np.load(DIRM / "emb_e5-base_en.npy")
    Em = np.load(DIRM / "emb_e5-base_multi.npy")
    mu = pd.read_csv(DIRM / "corpus_multi.csv")
    corpus = pd.read_csv(RAIZ_PROYECTO / "resultados" / "colab" / "corpus.csv")
    assert (corpus.doc_id.values == df.doc_id.values).all() and len(Ee) == len(df) and len(Em) == len(mu)
    Yen, Yx = df[ETIQUETAS].values, mu[ETIQUETAS].values
    C, u = elegir_emb(Ee, Yen, df.grupo.values, df, Em, Yx)
    X = np.vstack([Ee, Em]); Y = np.vstack([Yen, Yx])
    modelos = [(_lr(C).fit(X, Y[:, j]) if Y[:, j].sum() else None) for j in range(len(ETIQUETAS))]
    print(f"e5 multilingüe: C={C} umbral={u} | entrenado con {len(X)} párrafos (inglés + todos los idiomas)")
    return {"tipo": "e5", "encoder": ENCODER, "prefijo": PREFIJO, "max_len": MAX_LEN,
            "etiquetas": ETIQUETAS, "C": C, "umbral": u, "modelos": modelos}, (C, u)


def entrenar_tfidf(df):
    etq = df[df.estado == "etiquetado"].reset_index(drop=True)   # modelo clásico: solo párrafos con encuadre
    Y = etq[ETIQUETAS].values
    oof = {C: np.zeros(Y.shape) for C in GRID_C}
    for itr, ite in GroupKFold(3).split(etq, groups=etq.grupo.values):
        vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)
        Xtr = vec.fit_transform(etq.texto.iloc[itr]); Xte = vec.transform(etq.texto.iloc[ite])
        for C in GRID_C:
            for j, e in enumerate(ETIQUETAS):
                if Y[itr, j].sum():
                    oof[C][ite, j] = _lr(C).fit(Xtr, Y[itr, j]).predict_proba(Xte)[:, 1]
    mejor = (-1, None, None)
    for C in GRID_C:
        for u in GRID_UMBRAL:
            m = puntuar(etq, (oof[C] >= u).astype(int))[0]
            if m > mejor[0]:
                mejor = (m, C, float(u))
    _, C, u = mejor
    vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)
    X = vec.fit_transform(etq.texto)
    modelos = [(_lr(C).fit(X, Y[:, j]) if Y[:, j].sum() else None) for j in range(len(ETIQUETAS))]
    lex = CaracterizadorLexico().ajustar(etq.texto.tolist(), Y)   # léxico para inspección
    print(f"TF-IDF interpretable: C={C} umbral={u} | entrenado con {len(etq)} párrafos etiquetados (inglés)")
    return {"tipo": "tfidf", "etiquetas": ETIQUETAS, "C": C, "umbral": u,
            "vectorizador": vec, "modelos": modelos, "lexico_top": lex.top_palabras(12)}, (C, u)


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    SALIDA.mkdir(parents=True, exist_ok=True)
    df = preparar()
    e5, (c5, u5) = entrenar_e5(df)
    joblib.dump(e5, SALIDA / "e5_multilingue.joblib")
    tf, (ct, ut) = entrenar_tfidf(df)
    joblib.dump(tf, SALIDA / "tfidf_interpretable.joblib")
    meta = {"encoder": ENCODER, "prefijo": PREFIJO, "max_len": MAX_LEN, "etiquetas": ETIQUETAS,
            "e5": {"C": c5, "umbral": u5, "entrenamiento": "inglés + todos los idiomas"},
            "tfidf": {"C": ct, "umbral": ut, "entrenamiento": "inglés etiquetado"},
            "nota": "Modelos finales entrenados con todo el conjunto de entrenamiento; C y umbral por validación interna por noticia, sin usar datos de prueba."}
    (SALIDA / "metadata.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print("Guardado en", SALIDA)


if __name__ == "__main__":
    main()
