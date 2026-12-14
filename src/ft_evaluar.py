"""Evalúa con el scorer oficial las probabilidades del ajuste fino (salida de ft_local.py / colab_finetune.ipynb).

Por pliegue: el umbral global se elige con el scorer (micro-F1) sobre las filas de validación interna (split=val) y se aplica
a las de prueba (split=test). Con todas las predicciones fuera de pliegue se reportan A (todo el inglés) y B (solo
etiquetados, como subconjunto de A: el modelo se entrena con todos los párrafos, incluidos los vacíos).
Uso: python src/ft_evaluar.py <carpeta_con_pliegue*.csv> <nombre_corto>
Escribe resultados/finetune/{A,B}_<nombre>_OOF.csv (formato de comparacion_pareada.py).
"""
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).resolve().parent))
from cargador import ETIQUETAS, RAIZ_PROYECTO  # noqa: E402
from tfidf_cv import puntuar  # noqa: E402
from tfidf_mejoras import preparar  # noqa: E402

UMBRALES = np.arange(0.10, 0.91, 0.05)
LLAVE = ["doc_id", "inicio", "fin"]


def main(carpeta, nombre):
    df = preparar()
    archivos = sorted(Path(carpeta).glob("pliegue*.csv"))
    assert len(archivos) == 5, f"Se esperaban 5 pliegues, hay {len(archivos)}"
    pred = pd.DataFrame(index=range(len(df)), columns=ETIQUETAS, dtype=float)
    pos = {k: i for i, k in enumerate(zip(df.doc_id, df.inicio, df.fin))}
    umbrales = {}
    for f in archivos:
        o = pd.read_csv(f)
        P = o[["p_" + e for e in ETIQUETAS]].values
        idx = np.array([pos[k] for k in zip(o.doc_id, o.inicio, o.fin)])
        val, test = (o.split == "val").values, (o.split == "test").values
        dv = df.iloc[idx[val]].reset_index(drop=True)
        u = max(UMBRALES, key=lambda u: puntuar(dv, (P[val] >= u).astype(int))[0])
        k = int(o.pliegue[test].iloc[0])
        umbrales[k] = (round(float(u), 2), int(o.epoca.iloc[0]))
        assert set(df.pliegue.values[idx[test]]) == {k}, "las filas de prueba no corresponden al pliegue"
        pred.iloc[idx[test]] = (P[test] >= u).astype(int)
    assert pred.notna().all().all(), "hay párrafos de inglés sin predicción de prueba"
    pred = pred.values.astype(int)
    print("Umbral y mejor época por pliegue:", umbrales)
    salida = RAIZ_PROYECTO / "resultados" / "finetune"
    salida.mkdir(parents=True, exist_ok=True)
    for cn, mask in (("A_todo_con_None", np.ones(len(df), bool)), ("B_solo_etiquetados", (df.estado == "etiquetado").values)):
        d = df[mask].reset_index(drop=True)
        mi, ma, ma14 = puntuar(d, pred[mask])
        por_pl = [puntuar(d[d.pliegue == k], pred[mask][(d.pliegue == k).values])[0] for k in sorted(d.pliegue.unique())]
        print(f"{cn:20s} micro={mi:.4f} (±{np.std(por_pl, ddof=1):.3f}) macro={ma:.4f} macro14={ma14:.4f} "
              f"etiq/párrafo={pred[mask].sum(1).mean():.2f} None_pred={(pred[mask].sum(1) == 0).sum()}")
        out = d[["fuente", "doc_id", "inicio", "fin", "pliegue", "estado"]].copy()
        for j, e in enumerate(ETIQUETAS):
            out["pred_" + e] = pred[mask][:, j]
        out.to_csv(salida / f"{cn}_{nombre}_OOF.csv", index=False)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main(sys.argv[1], sys.argv[2])
