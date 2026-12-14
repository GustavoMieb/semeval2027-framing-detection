"""Comparación pareada por pliegue entre dos conjuntos de predicciones OOF (mismos párrafos y pliegues).

Para cada pliegue calcula micro-F1 (scorer) de ambos y su diferencia; además un bootstrap por noticia (grupos) de la
diferencia en el micro-F1 global, para dar un intervalo del 95 %.
Uso: python src/comparacion_pareada.py <OOF_base.csv> <OOF_nuevo.csv> [config: A|B]
"""
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).resolve().parent))
from cargador import ETIQUETAS  # noqa: E402
from tfidf_cv import puntuar  # noqa: E402
from tfidf_mejoras import preparar  # noqa: E402

SEMILLA = 2718


def main(ra, rb):
    a, b = pd.read_csv(ra), pd.read_csv(rb)
    df = preparar()
    llave = ["doc_id", "inicio", "fin"]
    d = a[llave].merge(df, on=llave, how="left")
    assert (a[llave].values == b[llave].values).all() and d[ETIQUETAS].notna().all().all()
    Pa, Pb = a[["pred_" + e for e in ETIQUETAS]].values, b[["pred_" + e for e in ETIQUETAS]].values
    pl = d.pliegue.values
    filas = []
    for k in sorted(set(pl)):
        i = np.where(pl == k)[0]
        ma, mb = puntuar(d.iloc[i], Pa[i])[0], puntuar(d.iloc[i], Pb[i])[0]
        filas.append((k, ma, mb, mb - ma))
    t = pd.DataFrame(filas, columns=["pliegue", "micro_base", "micro_nuevo", "dif"])
    print(t.round(4).to_string(index=False))
    print(f"Diferencia media por pliegue: {t.dif.mean():+.4f} (desv {t.dif.std(ddof=1):.4f}); "
          f"pliegues a favor del nuevo: {(t.dif > 0).sum()}/{len(t)}")
    # Bootstrap por grupo de noticias sobre el micro-F1 global
    rng = np.random.default_rng(SEMILLA)
    grupos = d.grupo.values
    idx_g = {g: np.where(grupos == g)[0] for g in np.unique(grupos)}
    claves = list(idx_g)
    difs = []
    for _ in range(500):
        partes = []
        for r, g in enumerate(rng.choice(claves, len(claves))):
            partes.append(idx_g[g])
        sel = np.concatenate(partes)
        # doc_id único por repetición: el scorer indexa por doc_id+offsets y colapsaría las copias
        reps = np.concatenate([np.full(len(p_), r) for r, p_ in enumerate(partes)])
        s_ = d.iloc[sel].copy()
        s_["doc_id"] = s_.doc_id + "#" + reps.astype(str)
        difs.append(puntuar(s_, Pb[sel])[0] - puntuar(s_, Pa[sel])[0])
    lo, hi = np.percentile(difs, [2.5, 97.5])
    print(f"Bootstrap por noticia (500 remuestreos): dif micro global {np.mean(difs):+.4f}, IC95 [{lo:+.4f}, {hi:+.4f}]")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main(sys.argv[1], sys.argv[2])
