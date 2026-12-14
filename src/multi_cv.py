"""¿Ayudan los datos de otros idiomas? Entrena con inglés + extras y evalúa SOLO en inglés (pliegues por noticia).

Mismo protocolo que emb_cv.py: pliegues externos de resultados/folds.csv; la validación interna (3 pliegues por noticia,
solo sobre el inglés del entrenamiento) elige C y un umbral global por micro-F1 del scorer. Los extras siempre se
añaden al entrenamiento y nunca a la evaluación. Representación: embeddings del mismo modelo multilingüe.
Configuraciones de entrenamiento: en (solo inglés), en+oct (BG y PT), en+todo.
Uso: python src/multi_cv.py <modelo> [peso_extras] [--excluir_solapados]     p. ej. python src/multi_cv.py e5-base 1.0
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
from tfidf_cv import puntuar, GRID_UMBRAL  # noqa: E402
from tfidf_mejoras import preparar  # noqa: E402

GRID_C = [0.1, 1.0, 10.0]
DIR = RAIZ_PROYECTO / "resultados" / "multilingue"


def probas(Xtr, Ytr, wtr, Xte, C):
    P = np.zeros((Xte.shape[0], Ytr.shape[1]))
    for j in range(Ytr.shape[1]):
        if Ytr[:, j].sum() == 0:
            continue
        P[:, j] = LogisticRegression(C=C, class_weight="balanced", max_iter=2000).fit(
            Xtr, Ytr[:, j], sample_weight=wtr).predict_proba(Xte)[:, 1]
    return P


def elegir(Xe, Ye, grupo, de, Xx, Yx, wx, lx=None):
    """C y umbral con validación interna sobre el inglés; los extras entran siempre al entrenamiento."""
    oof = {C: np.zeros(Ye.shape) for C in GRID_C}
    for itr, ite in GroupKFold(n_splits=3).split(Xe, groups=grupo):
        # Control de solapamiento: los extras equivalentes a noticias inglesas de la validación interna no se usan para entrenar
        ok = np.ones(len(Xx), bool) if lx is None else ~np.isin(lx, de.doc_id.values[ite])
        X = np.vstack([Xe[itr], Xx[ok]]); Y = np.vstack([Ye[itr], Yx[ok]]); w = np.concatenate([np.ones(len(itr)), wx[ok]])
        for C in GRID_C:
            oof[C][ite] = probas(X, Y, w, Xe[ite], C)
    mejor = (-1, None, None)
    for C in GRID_C:
        for u in GRID_UMBRAL:
            micro = puntuar(de, (oof[C] >= u).astype(int))[0]
            if micro > mejor[0]:
                mejor = (micro, C, float(u))
    return mejor[1], mejor[2]


def evaluar(Xe, d, Xx, Yx, peso, lx=None):
    Y = d[ETIQUETAS].values
    wx = np.full(len(Xx), peso)
    pred = np.zeros(Y.shape, dtype=int)
    micros = []
    for k in sorted(d.pliegue.unique()):
        itr, ite = np.where(d.pliegue.values != k)[0], np.where(d.pliegue.values == k)[0]
        # Control de solapamiento: los extras equivalentes a noticias inglesas del pliegue de prueba no se usan para entrenar
        ok = np.ones(len(Xx), bool) if lx is None else ~np.isin(lx, d.doc_id.values[ite])
        C, u = elegir(Xe[itr], Y[itr], d.grupo.values[itr], d.iloc[itr].reset_index(drop=True), Xx[ok], Yx[ok], wx[ok],
                      None if lx is None else lx[ok])
        X = np.vstack([Xe[itr], Xx[ok]]); Yt = np.vstack([Y[itr], Yx[ok]]); w = np.concatenate([np.ones(len(itr)), wx[ok]])
        pred[ite] = (probas(X, Yt, w, Xe[ite], C) >= u).astype(int)
        micros.append(puntuar(d.iloc[ite], pred[ite])[0])
    mi, ma, ma14 = puntuar(d, pred)
    return {"micro_OOF": mi, "macro_OOF": ma, "macro14_OOF": ma14, "micro_desv": np.std(micros, ddof=1),
            "etiq_por_parrafo": pred.sum(1).mean()}, pred


def main(modelo, peso, excluir=False):
    df = preparar()
    corpus = pd.read_csv(RAIZ_PROYECTO / "resultados" / "colab" / "corpus.csv")
    assert (corpus.doc_id.values == df.doc_id.values).all() and (corpus.inicio.values == df.inicio.values).all()
    Ee = np.load(DIR / f"emb_{modelo}_en.npy"); Em = np.load(DIR / f"emb_{modelo}_multi.npy")
    mu = pd.read_csv(DIR / "corpus_multi.csv")
    # Las etiquetas de mu salen del mismo cargador; las 14 columnas ya son binarias
    assert len(Ee) == len(df) and len(Em) == len(mu)
    sets = {"en": np.zeros(len(mu), bool), "en+oct": mu.fuente.str.startswith("oct_").values,
            "en+todo": np.ones(len(mu), bool)}
    # Documento inglés equivalente de cada párrafo extra (vacío si no hay): ver resultados/multilingue/solapamientos_confirmados.csv
    lx = np.full(len(mu), "", dtype=object)
    if excluir:
        conf = pd.read_csv(DIR / "solapamientos_confirmados.csv")
        conf = conf[conf.estado == "confirmada"]
        for r in conf.itertuples():
            lx[((mu.fuente == r.fuente_extra) & (mu.doc_id == r.doc_extra)).values] = r.doc_en
        print("Párrafos extra con equivalente inglés a controlar:", int((lx != "").sum()), flush=True)
    sufijo = "_sinsolap" if excluir else ""
    filas = []
    for cn, mask in (("A_todo_con_None", np.ones(len(df), bool)), ("B_solo_etiquetados", (df.estado == "etiquetado").values)):
        d = df[mask].reset_index(drop=True)
        for sn, m in sets.items():
            # En B los extras vacíos de oct no entran (B = solo párrafos etiquetados)
            mm = m & (mu.estado == "etiquetado").values if cn.startswith("B") else m
            res, pred = evaluar(Ee[mask], d, Em[mm], mu.loc[mm, ETIQUETAS].values, peso, lx[mm] if excluir else None)
            filas.append({"config": cn, "entrenamiento": sn, "n_extra": int(mm.sum()), "peso_extras": peso, **res})
            print(f"{cn:20s} {sn:8s} extras={int(mm.sum()):5d} micro={res['micro_OOF']:.4f} (±{res['micro_desv']:.3f}) "
                  f"macro={res['macro_OOF']:.4f} macro14={res['macro14_OOF']:.4f} etiq/párrafo={res['etiq_por_parrafo']:.2f}",
                  flush=True)
            out = d[["fuente", "doc_id", "inicio", "fin", "pliegue", "estado"]].copy()
            for j, e in enumerate(ETIQUETAS):
                out["pred_" + e] = pred[:, j]
            out.to_csv(DIR / f"{cn}_{sn.replace('+', '_')}_{modelo}_w{peso}{sufijo}_OOF.csv", index=False)
    pd.DataFrame(filas).to_csv(DIR / f"resumen_{modelo}_w{peso}{sufijo}.csv", index=False)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main(sys.argv[1], float(sys.argv[2]) if len(sys.argv) > 2 else 1.0, "--excluir_solapados" in sys.argv)
