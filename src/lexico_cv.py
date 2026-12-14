"""Evalúa el léxico de encuadres como rasgos, con el mismo protocolo que tfidf_cv.py (pliegues por noticia, scorer).

Variantes:
  tfidf          : TF-IDF (1-2 gramas) + LR  (= referencia de tfidf_cv.py)
  tfidf+lexico   : TF-IDF + 14 rasgos de log-odds por encuadre (estandarizados con el train)
  solo_lexico    : únicamente los 14 rasgos de log-odds (¿cuánto captura la señal léxica por sí sola?)
El léxico (CaracterizadorLexico) se ajusta SOLO con el entrenamiento de cada pliegue y, dentro, con cada pliegue interno,
para no filtrar información de validación/prueba. C y umbral global se eligen por micro-F1 del scorer en la validación interna.
Uso: python src/lexico_cv.py
"""
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).resolve().parent))
from cargador import ETIQUETAS, RAIZ_PROYECTO  # noqa: E402
from tfidf_cv import puntuar, GRID_C, GRID_UMBRAL  # noqa: E402
from tfidf_mejoras import preparar  # noqa: E402
from lexico_encuadres import CaracterizadorLexico  # noqa: E402

SALIDA = RAIZ_PROYECTO / "resultados" / "lexico"


def rasgos_lexico(tr, te):
    """Ajusta el léxico con tr y devuelve rasgos estandarizados (media/desv del train) para tr y te."""
    lex = CaracterizadorLexico().ajustar(tr.texto.tolist(), tr[ETIQUETAS].values)
    Ftr, Fte = lex.transformar(tr.texto.tolist()), lex.transformar(te.texto.tolist())
    mu, sd = Ftr.mean(0), Ftr.std(0)
    sd[sd == 0] = 1
    return (Ftr - mu) / sd, (Fte - mu) / sd


def matrices(tr, te, variante):
    if variante == "solo_lexico":
        Ftr, Fte = rasgos_lexico(tr, te)
        return sp.csr_matrix(Ftr), sp.csr_matrix(Fte)
    vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)
    Xtr, Xte = vec.fit_transform(tr.texto), vec.transform(te.texto)
    if variante == "tfidf+lexico":
        Ftr, Fte = rasgos_lexico(tr, te)
        Xtr = sp.hstack([Xtr, sp.csr_matrix(Ftr)]).tocsr()
        Xte = sp.hstack([Xte, sp.csr_matrix(Fte)]).tocsr()
    return Xtr, Xte


def probas(tr, te, C, variante):
    Xtr, Xte = matrices(tr, te, variante)
    P = np.zeros((len(te), len(ETIQUETAS)))
    for j, e in enumerate(ETIQUETAS):
        if tr[e].sum() == 0:
            continue
        P[:, j] = LogisticRegression(C=C, class_weight="balanced", max_iter=1000).fit(Xtr, tr[e]).predict_proba(Xte)[:, 1]
    return P


def elegir(tr, variante):
    oof = {C: np.zeros((len(tr), len(ETIQUETAS))) for C in GRID_C}
    for itr, ite in GroupKFold(n_splits=3).split(tr, groups=tr.grupo.values):
        for C in GRID_C:
            oof[C][ite] = probas(tr.iloc[itr], tr.iloc[ite], C, variante)
    mejor = (-1, None, None)
    for C in GRID_C:
        for u in GRID_UMBRAL:
            micro = puntuar(tr, (oof[C] >= u).astype(int))[0]
            if micro > mejor[0]:
                mejor = (micro, C, float(u))
    return mejor[1], mejor[2]


def evaluar(d, variante):
    pred = np.zeros((len(d), len(ETIQUETAS)), dtype=int)
    micros = []
    for k in sorted(d.pliegue.unique()):
        tr = d[d.pliegue != k].reset_index(drop=True)
        ite = np.where(d.pliegue.values == k)[0]
        te = d.iloc[ite]
        C, u = elegir(tr, variante)
        pred[ite] = (probas(tr, te, C, variante) >= u).astype(int)
        micros.append(puntuar(te, pred[ite])[0])
    mi, ma, ma14 = puntuar(d, pred)
    return {"micro_OOF": mi, "macro_OOF": ma, "macro14_OOF": ma14, "micro_desv": np.std(micros, ddof=1),
            "etiq_por_parrafo": pred.sum(1).mean()}, pred


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    SALIDA.mkdir(parents=True, exist_ok=True)
    df = preparar()
    filas = []
    for cn, mask in (("A_todo_con_None", np.ones(len(df), bool)), ("B_solo_etiquetados", (df.estado == "etiquetado").values)):
        d = df[mask].reset_index(drop=True)
        for v in ("tfidf", "tfidf+lexico", "solo_lexico"):
            res, pred = evaluar(d, v)
            filas.append({"config": cn, "variante": v, **res})
            out = d[["fuente", "doc_id", "inicio", "fin", "pliegue", "estado"]].copy()
            for j, e in enumerate(ETIQUETAS):
                out["pred_" + e] = pred[:, j]
            out.to_csv(SALIDA / f"{cn}_{v.replace('+', '_')}_OOF.csv", index=False)
            print(f"{cn:20s} {v:14s} micro={res['micro_OOF']:.4f} (±{res['micro_desv']:.3f}) macro={res['macro_OOF']:.4f} "
                  f"macro14={res['macro14_OOF']:.4f} etiq/párrafo={res['etiq_por_parrafo']:.2f}", flush=True)
    pd.DataFrame(filas).to_csv(SALIDA / "resumen.csv", index=False)


if __name__ == "__main__":
    main()
