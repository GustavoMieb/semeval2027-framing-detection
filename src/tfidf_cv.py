"""Primera solución de referencia: TF-IDF + regresión logística (una por etiqueta), con validación cruzada por noticia.

Protocolo (todo se ajusta solo con el entrenamiento de cada pliegue externo):
  * Pliegues externos: resultados/folds.csv (5, por noticia, noticias con párrafos compartidos juntas).
  * TF-IDF (palabras 1-2 gramas, min_df=2, sublinear_tf) se ajusta en el entrenamiento del pliegue.
  * Hiperparámetros (C de la regresión y umbral global) se eligen con una validación cruzada interna
    por noticia (3 pliegues) sobre el entrenamiento, maximizando micro-F1 del scorer oficial.
  * El pliegue externo se usa una sola vez para evaluar.
Configuraciones: A (1301 párrafos, vacío/No framing = None) y B (solo 1041 etiquetados).
Métricas: funciones del scorer oficial (micro-F1 y macro-F1 con None) + macro-F1 sobre las 14 etiquetas.
Uso: python src/tfidf_cv.py
"""
import importlib.util
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import GroupKFold

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).resolve().parent))
from cargador import cargar_corpus, ETIQUETAS, RAIZ_PROYECTO  # noqa: E402
from validacion import grupos_de_noticias  # noqa: E402

SEMILLA = 2718
GRID_C = [0.5, 2.0, 8.0]
GRID_UMBRAL = np.arange(0.20, 0.71, 0.05)
SALIDA = RAIZ_PROYECTO / "resultados" / "tfidf"

# El scorer oficial se carga como módulo para usar exactamente su función evaluate()
_spec = importlib.util.spec_from_file_location(
    "scorer1", RAIZ_PROYECTO / "datos_oficiales/starter-kit/starter-kit/subtask1/scorer-subtask-1.py")
scorer = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(scorer)


def puntuar(df, pred_mat):
    """micro y macro (scorer oficial, con None) y macro sobre las 14 etiquetas."""
    gold = [{"doc_id": r.doc_id, "begin_span": str(r.inicio), "end_span": str(r.fin),
             "frames": [e for e in r.etiquetas if e in ETIQUETAS]} for r in df.itertuples()]
    pred = [{"doc_id": r.doc_id, "begin_span": str(r.inicio), "end_span": str(r.fin),
             "frames": [e for e, v in zip(ETIQUETAS, fila) if v]} for r, fila in zip(df.itertuples(), pred_mat)]
    macro, micro = scorer.evaluate(pred, gold, ETIQUETAS)
    y = df[ETIQUETAS].values
    macro14 = f1_score(y, pred_mat, average="macro", zero_division=0)
    return micro, macro, macro14


def ajustar_predecir(tr, te, C):
    """Devuelve probabilidades para `te` con un modelo ajustado solo en `tr`."""
    vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)
    Xtr = vec.fit_transform(tr.texto)
    Xte = vec.transform(te.texto)
    P = np.zeros((len(te), len(ETIQUETAS)))
    for j, e in enumerate(ETIQUETAS):
        ytr = tr[e].values
        if ytr.sum() == 0:
            continue
        lr = LogisticRegression(C=C, class_weight="balanced", max_iter=1000)
        P[:, j] = lr.fit(Xtr, ytr).predict_proba(Xte)[:, 1]
    return P


def elegir_hiperparametros(tr):
    """Validación cruzada interna por noticia (3 pliegues): elige (C, umbral) por micro-F1 del scorer."""
    g = tr.grupo.values
    mejor = (-1, None, None)
    oof = {C: np.zeros((len(tr), len(ETIQUETAS))) for C in GRID_C}
    for itr, ite in GroupKFold(n_splits=3).split(tr, groups=g):
        for C in GRID_C:
            oof[C][ite] = ajustar_predecir(tr.iloc[itr], tr.iloc[ite], C)
    for C in GRID_C:
        for u in GRID_UMBRAL:
            micro, _, _ = puntuar(tr, (oof[C] >= u).astype(int))
            if micro > mejor[0]:
                mejor = (micro, C, float(u))
    return mejor


def evaluar_config(nombre, df):
    filas, oof_total = [], np.zeros((len(df), len(ETIQUETAS)), dtype=int)
    for k in sorted(df.pliegue.unique()):
        tr, te = df[df.pliegue != k], df[df.pliegue == k]
        micro_in, C, u = elegir_hiperparametros(tr.reset_index(drop=True))
        P = ajustar_predecir(tr, te, C)
        pred = (P >= u).astype(int)
        oof_total[np.where(df.pliegue.values == k)[0]] = pred
        mi, ma, ma14 = puntuar(te, pred)
        filas.append({"config": nombre, "pliegue": k, "C": C, "umbral": round(u, 2),
                      "micro_val_interna": round(micro_in, 4), "micro": mi, "macro": ma, "macro14": ma14,
                      "n_test": len(te)})
        print(f"  {nombre} pliegue {k}: C={C} umbral={u:.2f} | micro={mi:.4f} macro={ma:.4f} macro14={ma14:.4f}", flush=True)
    return pd.DataFrame(filas), oof_total


def main():
    SALIDA.mkdir(parents=True, exist_ok=True)
    df = cargar_corpus().merge(
        pd.read_csv(RAIZ_PROYECTO / "resultados" / "folds.csv"), on=["fuente", "doc_id", "inicio", "fin"])
    df["grupo"] = grupos_de_noticias(df)
    configs = {"A_todo_con_None": df.reset_index(drop=True),
               "B_solo_etiquetados": df[df.estado == "etiquetado"].reset_index(drop=True)}
    resumen, por_pliegue = [], []
    for nombre, d in configs.items():
        print(f"\n== {nombre} ({len(d)} párrafos)", flush=True)
        r, oof = evaluar_config(nombre, d)
        por_pliegue.append(r)
        mi, ma, ma14 = puntuar(d, oof)
        resumen.append({"config": nombre, "micro_OOF": mi, "macro_OOF": ma, "macro14_OOF": ma14,
                        "micro_media_pliegues": r.micro.mean(), "micro_desv": r.micro.std(),
                        "macro14_media": r.macro14.mean(), "macro14_desv": r.macro14.std()})
        # F1 por etiqueta sobre las predicciones fuera de pliegue
        pe = pd.DataFrame({"etiqueta": ETIQUETAS,
                           "soporte": d[ETIQUETAS].sum().values,
                           "F1": [f1_score(d[e], oof[:, j], zero_division=0) for j, e in enumerate(ETIQUETAS)]})
        pe.to_csv(SALIDA / f"{nombre}_f1_por_etiqueta.csv", index=False)
        out = d[["fuente", "doc_id", "inicio", "fin", "pliegue", "estado"]].copy()
        for j, e in enumerate(ETIQUETAS):
            out["pred_" + e] = oof[:, j]
        out.to_csv(SALIDA / f"{nombre}_predicciones_OOF.csv", index=False)
        print(pe.sort_values("F1").to_string(index=False))
    pd.concat(por_pliegue).to_csv(SALIDA / "resultados_por_pliegue.csv", index=False)
    pd.DataFrame(resumen).to_csv(SALIDA / "resumen.csv", index=False)
    print("\nRESUMEN"); print(pd.DataFrame(resumen).round(4).to_string(index=False))


if __name__ == "__main__":
    main()
