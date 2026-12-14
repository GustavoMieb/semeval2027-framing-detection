"""Mejoras sobre la referencia TF-IDF (mismo protocolo, mismos pliegues y métricas que tfidf_cv.py).

Variantes (cada una se evalúa por separado para poder atribuir el efecto):
  base      : umbral global (= referencia de tfidf_cv.py)
  umbral_et : umbral por etiqueta (elegido en la validación interna; si la etiqueta tiene < 20 positivos
              en el entrenamiento se usa el umbral global)
  contexto  : + posición del párrafo (titular/cuerpo/último, posición relativa) y TF-IDF del párrafo
              anterior y del siguiente de la misma noticia (peso 0.5)
  ctx+umbral: contexto + umbral por etiqueta
Los vecinos se calculan con TODOS los párrafos de la noticia, también en la configuración B.
Uso: python src/tfidf_mejoras.py
"""
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import GroupKFold

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).resolve().parent))
from cargador import cargar_corpus, ETIQUETAS, RAIZ_PROYECTO  # noqa: E402
from tfidf_cv import puntuar, GRID_C, GRID_UMBRAL  # noqa: E402
from validacion import grupos_de_noticias  # noqa: E402

SALIDA = RAIZ_PROYECTO / "resultados" / "tfidf_mejoras"
MIN_POS_UMBRAL_ET = 20
PESO_CTX = 0.5


def preparar():
    df = cargar_corpus().merge(
        pd.read_csv(RAIZ_PROYECTO / "resultados" / "folds.csv"), on=["fuente", "doc_id", "inicio", "fin"])
    df = df.sort_values(["doc_id", "orden"]).reset_index(drop=True)
    df["grupo"] = grupos_de_noticias(df)
    g = df.groupby("doc_id")
    df["prev"] = g.texto.shift(1).fillna("")
    df["next"] = g.texto.shift(-1).fillna("")
    df["ctx"] = df.prev + " " + df.next
    df["es_titular"] = (df.orden == 0).astype(float)
    df["es_ultimo"] = (df.orden == df.n_parrafos_doc - 1).astype(float)
    df["relpos"] = df.orden / (df.n_parrafos_doc - 1).clip(lower=1)
    return df


def matrices(tr, te, contexto):
    vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)
    Xtr, Xte = vec.fit_transform(tr.texto), vec.transform(te.texto)
    if contexto:
        vc = TfidfVectorizer(ngram_range=(1, 1), min_df=2, sublinear_tf=True)
        Ctr, Cte = vc.fit_transform(tr.ctx), vc.transform(te.ctx)
        cols = ["es_titular", "es_ultimo", "relpos"]
        Xtr = sp.hstack([Xtr, PESO_CTX * Ctr, sp.csr_matrix(tr[cols].values)]).tocsr()
        Xte = sp.hstack([Xte, PESO_CTX * Cte, sp.csr_matrix(te[cols].values)]).tocsr()
    return Xtr, Xte


def probas(tr, te, C, contexto):
    Xtr, Xte = matrices(tr, te, contexto)
    P = np.zeros((len(te), len(ETIQUETAS)))
    for j, e in enumerate(ETIQUETAS):
        if tr[e].sum() == 0:
            continue
        P[:, j] = LogisticRegression(C=C, class_weight="balanced", max_iter=1000).fit(Xtr, tr[e]).predict_proba(Xte)[:, 1]
    return P


def elegir(tr, contexto):
    """Validación interna por noticia (3 pliegues): C y umbral global por micro-F1; umbrales por etiqueta."""
    oof = {C: np.zeros((len(tr), len(ETIQUETAS))) for C in GRID_C}
    for itr, ite in GroupKFold(n_splits=3).split(tr, groups=tr.grupo.values):
        for C in GRID_C:
            oof[C][ite] = probas(tr.iloc[itr], tr.iloc[ite], C, contexto)
    mejor = (-1, None, None)
    for C in GRID_C:
        for u in GRID_UMBRAL:
            micro = puntuar(tr, (oof[C] >= u).astype(int))[0]
            if micro > mejor[0]:
                mejor = (micro, C, float(u))
    _, C, ug = mejor
    umbrales = np.full(len(ETIQUETAS), ug)
    for j, e in enumerate(ETIQUETAS):
        if tr[e].sum() >= MIN_POS_UMBRAL_ET:
            umbrales[j] = max(GRID_UMBRAL, key=lambda u: f1_score(tr[e], oof[C][:, j] >= u, zero_division=0))
    return C, ug, umbrales


def evaluar(nombre, d, contexto, por_etiqueta):
    oof_pred = np.zeros((len(d), len(ETIQUETAS)), dtype=int)
    filas = []
    for k in sorted(d.pliegue.unique()):
        tr = d[d.pliegue != k].reset_index(drop=True)
        te_idx = np.where(d.pliegue.values == k)[0]
        te = d.iloc[te_idx]
        C, ug, ue = elegir(tr, contexto)
        P = probas(tr, te, C, contexto)
        umbral = ue if por_etiqueta else ug
        oof_pred[te_idx] = (P >= umbral).astype(int)
        mi, ma, ma14 = puntuar(te, oof_pred[te_idx])
        filas.append({"pliegue": k, "micro": mi, "macro": ma, "macro14": ma14})
    r = pd.DataFrame(filas)
    mi, ma, ma14 = puntuar(d, oof_pred)
    return {"micro_OOF": mi, "macro_OOF": ma, "macro14_OOF": ma14,
            "micro_media": r.micro.mean(), "micro_desv": r.micro.std(),
            "etiquetas_pred_por_parrafo": oof_pred.sum(1).mean()}, oof_pred


def main():
    SALIDA.mkdir(parents=True, exist_ok=True)
    df = preparar()
    configs = {"A_todo_con_None": df, "B_solo_etiquetados": df[df.estado == "etiquetado"].reset_index(drop=True)}
    variantes = {"base": (False, False), "umbral_et": (False, True),
                 "contexto": (True, False), "ctx+umbral": (True, True)}
    filas = []
    for cn, d in configs.items():
        for vn, (ctx, pe) in variantes.items():
            res, oof = evaluar(cn, d, ctx, pe)
            filas.append({"config": cn, "variante": vn, **res})
            pd.DataFrame(oof, columns=ETIQUETAS).assign(doc_id=d.doc_id, inicio=d.inicio, fin=d.fin).to_csv(
                SALIDA / f"{cn}_{vn.replace('+', '_')}_OOF.csv", index=False)
            print(f"{cn:20s} {vn:11s} micro={res['micro_OOF']:.4f} (±{res['micro_desv']:.3f}) macro={res['macro_OOF']:.4f} "
                  f"macro14={res['macro14_OOF']:.4f} etiq/párrafo={res['etiquetas_pred_por_parrafo']:.2f}", flush=True)
    pd.DataFrame(filas).to_csv(SALIDA / "resumen.csv", index=False)


if __name__ == "__main__":
    main()
