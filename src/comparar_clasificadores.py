"""Comparación de clasificadores con el MISMO protocolo que `tfidf_cv.py` y `emb_cv.py` (config A, principal).

Pregunta: ¿cambia el resultado si, en vez de regresión logística, usamos otro clasificador por etiqueta?
Representaciones: TF-IDF (1-2 gramas, ajustado por pliegue) y embeddings congelados `bge+mpnet`.
Clasificadores: LogReg (nuestra referencia), SVM lineal (calibrado), RandomForest y ComplementNB (solo TF-IDF).
Protocolo idéntico: CV externa de 5 pliegues por noticia; interna de 3 pliegues por noticia elige
(hiperparámetro, umbral) por micro-F1 del scorer oficial; el pliegue externo se evalúa una sola vez.
Uso: python src/comparar_clasificadores.py
"""
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.naive_bayes import ComplementNB
from sklearn.svm import LinearSVC

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).resolve().parent))
from cargador import ETIQUETAS, RAIZ_PROYECTO  # noqa: E402
from tfidf_cv import puntuar, GRID_UMBRAL  # noqa: E402
from tfidf_mejoras import preparar  # noqa: E402

SALIDA = RAIZ_PROYECTO / "resultados" / "comparacion_clasificadores.csv"

# Rejilla de hiperparámetros por clasificador (además del umbral global, que siempre se ajusta)
GRID = {
    "LogReg": [0.5, 2.0, 8.0],        # C
    "SVM-lineal": [0.1, 1.0],         # C
    "RandomForest": [1],              # min_samples_leaf (n_estimators fijo)
    "ComplementNB": [0.1, 0.3, 1.0],  # alpha
}


def hacer_clasificador(nombre, p):
    if nombre == "LogReg":
        return LogisticRegression(C=p, class_weight="balanced", max_iter=2000)
    if nombre == "SVM-lineal":
        return CalibratedClassifierCV(
            LinearSVC(C=p, class_weight="balanced", max_iter=5000), method="sigmoid", cv=3)
    if nombre == "RandomForest":
        return RandomForestClassifier(n_estimators=200, min_samples_leaf=p,
                                      class_weight="balanced_subsample", n_jobs=-1, random_state=2718)
    if nombre == "ComplementNB":
        return ComplementNB(alpha=p)
    raise ValueError(nombre)


def features(d, E, itr, ite):
    """Devuelve (Xtr, Xte). Si E es None, TF-IDF ajustado solo con el entrenamiento; si no, corta la matriz E."""
    if E is None:
        vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)
        return vec.fit_transform(d.texto.iloc[itr]), vec.transform(d.texto.iloc[ite])
    return E[itr], E[ite]


def probas(nombre, p, Xtr, Ytr, Xte):
    P = np.zeros((Xte.shape[0], Ytr.shape[1]))
    for j in range(Ytr.shape[1]):
        yj = Ytr[:, j]
        if yj.sum() == 0:
            continue
        clf = hacer_clasificador(nombre, p).fit(Xtr, yj)
        P[:, j] = clf.predict_proba(Xte)[:, 1]
    return P


def elegir(d, E, nombre):
    """CV interna por noticia (3 pliegues): elige (hiperparámetro, umbral) por micro-F1 del scorer."""
    Y = d[ETIQUETAS].values
    grid = GRID[nombre]
    oof = {p: np.zeros((len(d), len(ETIQUETAS))) for p in grid}
    for itr, ite in GroupKFold(n_splits=3).split(np.arange(len(d)), groups=d.grupo.values):
        Xtr, Xte = features(d, E, itr, ite)
        for p in grid:
            oof[p][ite] = probas(nombre, p, Xtr, Y[itr], Xte)
    mejor = (-1.0, None, None)
    for p in grid:
        for u in GRID_UMBRAL:
            micro = puntuar(d, (oof[p] >= u).astype(int))[0]
            if micro > mejor[0]:
                mejor = (micro, p, float(u))
    return mejor[1], mejor[2]


def evaluar(d, E, nombre):
    Y = d[ETIQUETAS].values
    pred = np.zeros(Y.shape, dtype=int)
    micros = []
    for k in sorted(d.pliegue.unique()):
        itr = np.where(d.pliegue.values != k)[0]
        ite = np.where(d.pliegue.values == k)[0]
        dtr = d.iloc[itr].reset_index(drop=True)
        Etr = None if E is None else E[itr]
        p, u = elegir(dtr, Etr, nombre)
        Xtr, Xte = features(d, E, itr, ite)
        pred[ite] = (probas(nombre, p, Xtr, Y[itr], Xte) >= u).astype(int)
        micros.append(puntuar(d.iloc[ite], pred[ite])[0])
        print(f"    {nombre:13s} pliegue {k}: p={p} umbral={u:.2f} micro={micros[-1]:.4f}", flush=True)
    mi, ma, ma14 = puntuar(d, pred)
    return {"micro_OOF": mi, "macro_OOF": ma, "macro14_OOF": ma14,
            "micro_media": float(np.mean(micros)), "micro_desv": float(np.std(micros, ddof=1)),
            "etiq_por_parrafo": float(pred.sum(1).mean())}


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    df = preparar()
    corpus = pd.read_csv(RAIZ_PROYECTO / "resultados" / "colab" / "corpus.csv")
    assert (corpus.doc_id.values == df.doc_id.values).all() and (corpus.inicio.values == df.inicio.values).all(), \
        "El orden de los embeddings no coincide con preparar()"
    bge = np.load(RAIZ_PROYECTO / "resultados" / "colab" / "emb_bge-base.npy")
    mpn = np.load(RAIZ_PROYECTO / "resultados" / "colab" / "emb_mpnet.npy")
    E = np.hstack([bge, mpn]).astype(np.float32)
    d = df.reset_index(drop=True)                         # config A (principal): todos los párrafos, con None
    assert E.shape[0] == len(d)

    representaciones = [("TF-IDF", None, ["LogReg", "SVM-lineal", "RandomForest", "ComplementNB"]),
                        ("Embeddings bge+mpnet", E, ["LogReg", "SVM-lineal", "RandomForest"])]
    filas = []
    for rep_nombre, Erep, clasificadores in representaciones:
        print(f"\n== {rep_nombre} (config A, {len(d)} párrafos)", flush=True)
        for clf in clasificadores:
            res = evaluar(d, Erep, clf)
            filas.append({"representacion": rep_nombre, "clasificador": clf, **res})
            print(f"  -> {clf:13s} micro={res['micro_OOF']:.4f} (±{res['micro_desv']:.3f}) "
                  f"macro={res['macro_OOF']:.4f} macro14={res['macro14_OOF']:.4f} "
                  f"etiq/párrafo={res['etiq_por_parrafo']:.2f}", flush=True)
    tabla = pd.DataFrame(filas)
    tabla.to_csv(SALIDA, index=False)
    print("\n================ RESUMEN (config A) ================")
    print(tabla.round(4).to_string(index=False))
    print("\nEscrito:", SALIDA)


if __name__ == "__main__":
    main()
