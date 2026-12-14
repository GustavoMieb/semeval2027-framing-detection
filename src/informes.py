"""Funciones auxiliares para los cuadernos: tablas a partir de resultados ya guardados (no entrenan nada)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_fscore_support

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cargador import ETIQUETAS, RAIZ_PROYECTO, cargar_corpus  # noqa: E402


def tabla_por_etiqueta(ruta_oof):
    """Precisión, exhaustividad y F1 por etiqueta de un archivo de predicciones fuera de pliegue."""
    o = pd.read_csv(ruta_oof)
    d = o[["doc_id", "inicio", "fin"]].merge(cargar_corpus(), on=["doc_id", "inicio", "fin"], how="left")
    Y, P = d[ETIQUETAS].values, o[["pred_" + e for e in ETIQUETAS]].values
    p, r, f, s = precision_recall_fscore_support(Y, P, zero_division=0)
    return pd.DataFrame({"etiqueta": ETIQUETAS, "P": p, "R": r, "F1": f, "soporte": s, "predicha": P.sum(0)}).set_index("etiqueta")


def resumen(ruta, columnas=("micro_OOF", "macro_OOF", "macro14_OOF", "micro_desv")):
    r = pd.read_csv(ruta)
    return r[[c for c in r.columns if c not in columnas] + [c for c in columnas if c in r.columns]]
