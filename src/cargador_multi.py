"""Cargador de los párrafos de los idiomas distintos del inglés (solo para ENTRENAR; nunca se evalúa con ellos).

Mismo formato y mismas reglas que cargador.py (texto = raw[inicio:fin], sin normalizar). Fuentes:
  trainA_<idioma> : initial-training-data/.../TRAIN-A (DE, FR, IT, PL, RU)
  trainB_<idioma> : initial-training-data/.../TRAIN-B sin EN (DE, ES, FR, GR, IT, KA, PL, RU)
  oct_BG, oct_PT  : training-second-batch-oct (con párrafos vacíos, igual que oct_EN)
Uso: python src/cargador_multi.py   (escribe resultados/multilingue/corpus_multi.csv)
"""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cargador import ETIQUETAS, RAIZ_DATOS, RAIZ_PROYECTO, _estado, _leer  # noqa: E402

INICIAL = RAIZ_DATOS / "initial-training-data" / "subtask1"


def fuentes_multi():
    f = {}
    for sub, pref in (("SEMEVAL23_FRAMING_INITIAL_TRAIN-A", "trainA"), ("SEMEVAL23_FRAMING_INITIAL_TRAIN-B", "trainB")):
        for d in sorted((INICIAL / sub).iterdir()):
            if d.is_dir() and d.name != "EN":
                f[f"{pref}_{d.name}"] = d
    for idioma in ("BG", "PT"):
        f[f"oct_{idioma}"] = RAIZ_DATOS / "training-second-batch-oct" / idioma
    return f


def cargar_multi():
    filas = []
    for fuente, d in fuentes_multi().items():
        for ruta in sorted((d / "annotations-st1").glob("*.txt")):
            doc = ruta.name
            raw = _leer(d / "raw-documents" / doc)
            anns = [l.rstrip("\r").split("\t") for l in _leer(ruta).split("\n") if l.rstrip("\r")]
            for orden, c in enumerate(anns):
                ini, fin = int(c[0]), int(c[1])
                et = [x for x in c[2:] if x]
                filas.append({"fuente": fuente, "idioma": fuente.split("_")[1], "doc_id": doc, "orden": orden,
                              "n_parrafos_doc": len(anns), "inicio": ini, "fin": fin, "etiquetas": et,
                              "estado": _estado(et), "texto": raw[ini:fin]})
    df = pd.DataFrame(filas)
    for e in ETIQUETAS:
        df[e] = df["etiquetas"].apply(lambda l: int(e in l))
    return df


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    df = cargar_multi()
    print(df.groupby(["fuente", "estado"]).size().unstack(fill_value=0))
    print("Párrafos:", len(df), "| textos vacíos:", int((df.texto.str.strip() == "").sum()),
          "| etiquetas fuera de las 14:", sorted({x for l in df.etiquetas for x in l if x not in ETIQUETAS}))
    salida = RAIZ_PROYECTO / "resultados" / "multilingue"
    salida.mkdir(parents=True, exist_ok=True)
    df.drop(columns=["etiquetas"]).to_csv(salida / "corpus_multi.csv", index=False)
