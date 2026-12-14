"""Embeddings congelados + regresión logística por etiqueta, mismo protocolo que tfidf_cv.py.

Pliegues externos: resultados/folds.csv. Dentro de cada entrenamiento, validación interna por noticia (3 pliegues)
elige C y un umbral global por micro-F1 del scorer. El pliegue externo se usa una sola vez.
Variantes de representación: bge-base, mpnet y la concatenación de ambos.
Uso: python src/emb_cv.py
"""
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import GroupKFold

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).resolve().parent))
from cargador import ETIQUETAS, RAIZ_PROYECTO  # noqa: E402
from tfidf_cv import puntuar, GRID_UMBRAL  # noqa: E402
from tfidf_mejoras import preparar  # noqa: E402

GRID_C = [0.1, 1.0, 10.0]
SALIDA = RAIZ_PROYECTO / "resultados" / "embeddings"


def probas(Xtr, Ytr, Xte, C):
    P = np.zeros((Xte.shape[0], Ytr.shape[1]))
    for j in range(Ytr.shape[1]):
        if Ytr[:, j].sum() == 0:
            continue
        P[:, j] = LogisticRegression(C=C, class_weight="balanced", max_iter=2000).fit(Xtr, Ytr[:, j]).predict_proba(Xte)[:, 1]
    return P


def elegir(X, d):
    Y = d[ETIQUETAS].values
    oof = {C: np.zeros(Y.shape) for C in GRID_C}
    for itr, ite in GroupKFold(n_splits=3).split(X, groups=d.grupo.values):
        for C in GRID_C:
            oof[C][ite] = probas(X[itr], Y[itr], X[ite], C)
    mejor = (-1, None, None)
    for C in GRID_C:
        for u in GRID_UMBRAL:
            micro = puntuar(d, (oof[C] >= u).astype(int))[0]
            if micro > mejor[0]:
                mejor = (micro, C, float(u))
    return mejor[1], mejor[2]


def evaluar(X, d):
    Y = d[ETIQUETAS].values
    pred = np.zeros(Y.shape, dtype=int)
    filas = []
    for k in sorted(d.pliegue.unique()):
        itr, ite = np.where(d.pliegue.values != k)[0], np.where(d.pliegue.values == k)[0]
        C, u = elegir(X[itr], d.iloc[itr].reset_index(drop=True))
        pred[ite] = (probas(X[itr], Y[itr], X[ite], C) >= u).astype(int)
        filas.append(puntuar(d.iloc[ite], pred[ite])[0])
    mi, ma, ma14 = puntuar(d, pred)
    return {"micro_OOF": mi, "macro_OOF": ma, "macro14_OOF": ma14, "micro_media": np.mean(filas),
            "micro_desv": np.std(filas, ddof=1), "etiq_por_parrafo": pred.sum(1).mean()}, pred


def main():
    SALIDA.mkdir(parents=True, exist_ok=True)
    df = preparar()
    corpus = pd.read_csv(RAIZ_PROYECTO / "resultados" / "colab" / "corpus.csv")
    # El orden de los embeddings es el de corpus.csv: comprobar que coincide con el de `preparar()`
    assert (corpus.doc_id.values == df.doc_id.values).all() and (corpus.inicio.values == df.inicio.values).all()
    emb = {n: np.load(RAIZ_PROYECTO / "resultados" / "colab" / f"emb_{n}.npy") for n in ("bge-base", "mpnet")}
    emb["bge+mpnet"] = np.hstack([emb["bge-base"], emb["mpnet"]])
    for n, E in emb.items():
        assert E.shape[0] == len(df)
    filas = []
    for cn, mask in (("A_todo_con_None", np.ones(len(df), bool)), ("B_solo_etiquetados", (df.estado == "etiquetado").values)):
        d = df[mask].reset_index(drop=True)
        for vn, E in emb.items():
            res, pred = evaluar(E[mask], d)
            filas.append({"config": cn, "representacion": vn, **res})
            out = d[["fuente", "doc_id", "inicio", "fin", "pliegue", "estado"]].copy()
            for j, e in enumerate(ETIQUETAS):
                out["pred_" + e] = pred[:, j]
            out.to_csv(SALIDA / f"{cn}_{vn.replace('+', '_')}_predicciones_OOF.csv", index=False)
            print(f"{cn:20s} {vn:10s} micro={res['micro_OOF']:.4f} (±{res['micro_desv']:.3f}) macro={res['macro_OOF']:.4f} "
                  f"macro14={res['macro14_OOF']:.4f} etiq/párrafo={res['etiq_por_parrafo']:.2f}", flush=True)
    pd.DataFrame(filas).to_csv(SALIDA / "resumen.csv", index=False)


if __name__ == "__main__":
    main()
