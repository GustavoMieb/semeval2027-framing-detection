"""A1 y A2 sobre embeddings (bge-base + mpnet concatenados), mismo protocolo y pliegues que emb_cv.py.

Variantes (cada cambio por separado y combinados):
  base          : class_weight='balanced', entrena con todos los párrafos (= emb_cv.py, bge+mpnet)
  A1_solo_etiq  : entrena solo con párrafos etiquetados (los vacíos/No framing no entran como negativos);
                  se evalúa igualmente sobre todos los párrafos de A. La elección de C y umbral usa la
                  validación interna sobre todos los párrafos del entrenamiento (con vacíos, métrica de A).
  A2_sin_peso   : sin class_weight (probabilidades no infladas), umbral en rejilla más baja
  A2_tope3      : balanced + como máximo 3 etiquetas por párrafo (las de mayor probabilidad sobre el umbral)
  A1+A2         : A1 + sin peso
En la configuración B (solo etiquetados) A1 coincide con base, por lo que no se repite.
Uso: python src/emb_mejoras.py
"""
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).resolve().parent))
from cargador import ETIQUETAS, RAIZ_PROYECTO  # noqa: E402
from tfidf_cv import puntuar  # noqa: E402
from tfidf_mejoras import preparar  # noqa: E402

GRID_C = [0.1, 1.0, 10.0]
UMBRALES_BALANCED = np.arange(0.20, 0.71, 0.05)
UMBRALES_SIN_PESO = np.arange(0.05, 0.61, 0.05)
SALIDA = RAIZ_PROYECTO / "resultados" / "embeddings_mejoras"


def probas(Xtr, Ytr, Xte, C, peso):
    P = np.zeros((Xte.shape[0], Ytr.shape[1]))
    for j in range(Ytr.shape[1]):
        if Ytr[:, j].sum() == 0:
            continue
        P[:, j] = LogisticRegression(C=C, class_weight=peso, max_iter=2000).fit(Xtr, Ytr[:, j]).predict_proba(Xte)[:, 1]
    return P


def decodificar(P, u, tope):
    pred = (P >= u).astype(int)
    if tope:
        for i in np.where(pred.sum(1) > tope)[0]:
            quitar = np.argsort(-P[i])[tope:]
            pred[i, quitar] = 0
    return pred


def ajustar(X, d, itr, ite, C, peso, solo_etiq):
    """Entrena con los índices itr (filtrados si solo_etiq) y devuelve probabilidades para ite."""
    if solo_etiq:
        itr = itr[(d.estado.values[itr] == "etiquetado")]
    Y = d[ETIQUETAS].values
    return probas(X[itr], Y[itr], X[ite], C, peso)


def elegir(X, d, idx, peso, solo_etiq, tope, umbrales):
    sub = d.iloc[idx].reset_index(drop=True)
    oof = {C: np.zeros((len(idx), len(ETIQUETAS))) for C in GRID_C}
    Xs = X[idx]
    for itr, ite in GroupKFold(n_splits=3).split(Xs, groups=sub.grupo.values):
        for C in GRID_C:
            oof[C][ite] = ajustar(Xs, sub, itr, ite, C, peso, solo_etiq)
    mejor = (-1, None, None)
    for C in GRID_C:
        for u in umbrales:
            m = puntuar(sub, decodificar(oof[C], u, tope))[0]
            if m > mejor[0]:
                mejor = (m, C, float(u))
    return mejor[1], mejor[2]


def evaluar(X, d, peso, solo_etiq, tope):
    umbrales = UMBRALES_BALANCED if peso == "balanced" else UMBRALES_SIN_PESO
    Y = d[ETIQUETAS].values
    pred = np.zeros(Y.shape, dtype=int)
    micro_p = []
    for k in sorted(d.pliegue.unique()):
        itr, ite = np.where(d.pliegue.values != k)[0], np.where(d.pliegue.values == k)[0]
        C, u = elegir(X, d, itr, peso, solo_etiq, tope, umbrales)
        P = ajustar(X, d, itr, ite, C, peso, solo_etiq)
        pred[ite] = decodificar(P, u, tope)
        micro_p.append(puntuar(d.iloc[ite], pred[ite])[0])
    mi, ma, ma14 = puntuar(d, pred)
    return {"micro_OOF": mi, "macro_OOF": ma, "macro14_OOF": ma14, "micro_desv": np.std(micro_p, ddof=1),
            "etiq_por_parrafo": pred.sum(1).mean(), "None_predichos": int((pred.sum(1) == 0).sum())}, pred


def main():
    SALIDA.mkdir(parents=True, exist_ok=True)
    df = preparar()
    corpus = pd.read_csv(RAIZ_PROYECTO / "resultados" / "colab" / "corpus.csv")
    assert (corpus.doc_id.values == df.doc_id.values).all() and (corpus.inicio.values == df.inicio.values).all()
    E = np.hstack([np.load(RAIZ_PROYECTO / "resultados" / "colab" / f"emb_{n}.npy") for n in ("bge-base", "mpnet")])
    variantes_A = {"base": ("balanced", False, None), "A1_solo_etiq": ("balanced", True, None),
                   "A2_sin_peso": (None, False, None), "A2_tope3": ("balanced", False, 3),
                   "A1+A2": (None, True, None)}
    variantes_B = {k: v for k, v in variantes_A.items() if k in ("base", "A2_sin_peso", "A2_tope3")}
    filas = []
    for cn, mask, variantes in (("A_todo_con_None", np.ones(len(df), bool), variantes_A),
                                ("B_solo_etiquetados", (df.estado == "etiquetado").values, variantes_B)):
        d = df[mask].reset_index(drop=True)
        for vn, (peso, solo, tope) in variantes.items():
            res, pred = evaluar(E[mask], d, peso, solo, tope)
            filas.append({"config": cn, "variante": vn, **res})
            out = d[["fuente", "doc_id", "inicio", "fin", "pliegue", "estado"]].copy()
            for j, e in enumerate(ETIQUETAS):
                out["pred_" + e] = pred[:, j]
            out.to_csv(SALIDA / f"{cn}_{vn.replace('+', '_')}_predicciones_OOF.csv", index=False)
            print(f"{cn:20s} {vn:13s} micro={res['micro_OOF']:.4f} (±{res['micro_desv']:.3f}) macro={res['macro_OOF']:.4f} "
                  f"macro14={res['macro14_OOF']:.4f} etiq/párrafo={res['etiq_por_parrafo']:.2f} None_pred={res['None_predichos']}",
                  flush=True)
    pd.DataFrame(filas).to_csv(SALIDA / "resumen.csv", index=False)


if __name__ == "__main__":
    main()
