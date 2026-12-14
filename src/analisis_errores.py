"""Análisis de errores de predicciones fuera de pliegue (OOF) de un método.

Uso: python src/analisis_errores.py resultados/tfidf/A_todo_con_None_predicciones_OOF.csv
Muestra: P/R/F1 por etiqueta, por posición del párrafo, por fuente, por número de etiquetas gold,
confusiones entre etiquetas y ejemplos de errores (texto original, en inglés).
"""
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_fscore_support

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).resolve().parent))
from cargador import cargar_corpus, ETIQUETAS  # noqa: E402


def main(ruta):
    o = pd.read_csv(ruta)
    d = cargar_corpus()
    d = o[["doc_id", "inicio", "fin"]].merge(d, on=["doc_id", "inicio", "fin"], how="left")
    P = o[["pred_" + e for e in ETIQUETAS]].values
    Y = d[ETIQUETAS].values
    d["pos"] = np.where(d.orden == 0, "titular", np.where(d.orden == d.n_parrafos_doc - 1, "ultimo", "cuerpo"))
    print(f"{ruta}\nPárrafos: {len(d)}\n")

    print("== Por etiqueta (precisión, exhaustividad, F1, soporte, veces predicha)")
    p, r, f, s = precision_recall_fscore_support(Y, P, zero_division=0)
    print(pd.DataFrame({"etiqueta": ETIQUETAS, "P": p.round(2), "R": r.round(2), "F1": f.round(2),
                        "soporte": s, "predicha": P.sum(0)}).sort_values("F1").to_string(index=False))

    print("\n== Aciertos por párrafo: Jaccard medio entre etiquetas gold y predichas (solo con gold no vacío)")
    def jac(y, p):
        u = (y | p).sum(); return (y & p).sum() / u if u else np.nan
    d["jaccard"] = [jac(y.astype(bool), p.astype(bool)) for y, p in zip(Y, P)]
    d["exacto"] = (Y == P).all(1)
    d["n_gold"] = Y.sum(1); d["n_pred"] = P.sum(1)
    e = d[d.n_gold > 0]
    print(f"Coincidencia exacta del conjunto de etiquetas: {e.exacto.mean():.3f} | Jaccard medio: {e.jaccard.mean():.3f}")
    print("Por número de etiquetas gold:\n", e.groupby("n_gold").agg(parrafos=("exacto", "size"), exacto=("exacto", "mean"),
          jaccard=("jaccard", "mean"), pred_media=("n_pred", "mean")).round(2).to_string())

    print("\n== Por posición y fuente (micro-F1 sobre las 14 etiquetas, solo gold no vacío)")
    for col in ("pos", "fuente"):
        filas = []
        for k, g in e.groupby(col):
            i = g.index
            tp = (Y[i] & P[i]).sum(); fp = ((1 - Y[i]) & P[i]).sum(); fn = (Y[i] & (1 - P[i])).sum()
            filas.append((k, len(g), round(2 * tp / max(2 * tp + fp + fn, 1), 3)))
        print(pd.DataFrame(filas, columns=[col, "parrafos", "micro_F1"]).to_string(index=False))

    print("\n== Confusiones: ante un falso negativo de la etiqueta de la fila, qué se predijo (fracción de FN)")
    conf = np.zeros((14, 14))
    for i in range(len(d)):
        for a in np.where((Y[i] == 1) & (P[i] == 0))[0]:
            for b in np.where((P[i] == 1) & (Y[i] == 0))[0]:
                conf[a, b] += 1
    fn = ((Y == 1) & (P == 0)).sum(0)
    filas = []
    for a in range(14):
        top = np.argsort(-conf[a])[:2]
        filas.append((ETIQUETAS[a], int(fn[a]), "; ".join(f"{ETIQUETAS[b]} ({conf[a, b] / max(fn[a], 1):.2f})" for b in top)))
    print(pd.DataFrame(filas, columns=["etiqueta omitida", "FN", "más predichas en su lugar"]).to_string(index=False))

    print("\n== Ejemplos (semilla 2718): 3 falsos positivos sin etiqueta gold y 3 omisiones totales")
    rng = np.random.default_rng(2718)
    fp_ej = d[(d.n_gold == 0) & (d.n_pred > 0)]
    om_ej = d[(d.n_gold > 0) & (d.n_pred == 0)]
    print(f"(Falsos positivos totales: {len(fp_ej)}; omisiones totales: {len(om_ej)})")
    for titulo, sub in (("Predijo etiquetas donde el gold está vacío", fp_ej), ("No predijo nada donde hay gold", om_ej)):
        print("\n--", titulo)
        for i in rng.choice(sub.index, size=min(3, len(sub)), replace=False):
            r_ = d.loc[i]
            print(f"[{r_.doc_id} {r_.inicio}-{r_.fin}] gold={[x for x, v in zip(ETIQUETAS, Y[i]) if v]} "
                  f"pred={[x for x, v in zip(ETIQUETAS, P[i]) if v]}\n   {r_.texto[:220].replace(chr(10), ' ')}")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main(sys.argv[1])
