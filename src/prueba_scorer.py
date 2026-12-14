"""Prueba del scorer oficial con predicciones de referencia (NO son modelos).

Para cada configuración de evaluación escribe un gold en el formato del scorer y lo evalúa con:
  gold perfecto, todo vacío (None), una sola etiqueta para todos, las 14 etiquetas, y etiquetas al azar
  según su frecuencia (semilla 2718). Sirve para entender el comportamiento de la métrica y como piso.

Configuraciones:
  A_todo_con_None   : los 1301 párrafos; lista vacía y 'No framing' -> vacío (clase None del scorer)
  B_solo_etiquetados: solo los 1041 párrafos con etiquetas oficiales
Uso:  python src/prueba_scorer.py
"""
import subprocess
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cargador import cargar_corpus, ETIQUETAS, RAIZ_PROYECTO, RAIZ_DATOS  # noqa: E402

SCORER = RAIZ_PROYECTO / "datos_oficiales" / "starter-kit" / "starter-kit" / "subtask1" / "scorer-subtask-1.py"
LABELS = RAIZ_DATOS / "initial-training-data" / "subtask1" / "SEMEVAL23_FRAMING_INITIAL_TRAIN-B" / "labels.txt"
SALIDA = RAIZ_PROYECTO / "resultados" / "scorer_pruebas"
SEMILLA = 2718


def escribir(df, etiquetas_por_fila, ruta):
    with open(ruta, "w", encoding="utf-8", newline="") as f:
        for (_, r), et in zip(df.iterrows(), etiquetas_por_fila):
            f.write("\t".join([r.doc_id, str(r.inicio), str(r.fin)] + list(et)) + "\n")


def puntuar(gold, pred):
    p = subprocess.run([sys.executable, str(SCORER), "-g", str(gold), "-p", str(pred), "-f", str(LABELS), "-o"],
                       capture_output=True, text=True, encoding="utf-8")
    if p.returncode != 0 or not p.stdout.strip():
        return None, p.stdout + p.stderr
    micro, macro = p.stdout.strip().split("\t")
    return float(micro), float(macro)


def main():
    SALIDA.mkdir(parents=True, exist_ok=True)
    df = cargar_corpus()
    # Gold: solo las 14 etiquetas oficiales; 'No framing' y vacío -> lista vacía
    df["gold"] = df.etiquetas.map(lambda l: [e for e in l if e in ETIQUETAS])
    rng = np.random.default_rng(SEMILLA)
    configs = {"A_todo_con_None": df, "B_solo_etiquetados": df[df.estado == "etiquetado"].reset_index(drop=True)}
    for nombre, d in configs.items():
        frec = d[ETIQUETAS].mean().values   # probabilidad marginal de cada etiqueta en esta configuración
        azar = [[e for e, p in zip(ETIQUETAS, frec) if rng.random() < p] for _ in range(len(d))]
        preds = {
            "gold_perfecto": list(d.gold),
            "todo_vacio": [[] for _ in range(len(d))],
            "solo_Security_and_defense": [["Security_and_defense"] for _ in range(len(d))],
            "las_14_etiquetas": [list(ETIQUETAS) for _ in range(len(d))],
            "azar_segun_frecuencia": azar,
        }
        gold = SALIDA / f"{nombre}_gold.tsv"
        escribir(d, list(d.gold), gold)
        print(f"\n== {nombre}: {len(d)} párrafos, con None en gold: {sum(1 for g in d.gold if not g)}")
        print(f"{'predicción':32s} micro-F1  macro-F1")
        for pn, pe in preds.items():
            ruta = SALIDA / f"{nombre}_pred_{pn}.tsv"
            escribir(d, pe, ruta)
            mi, ma = puntuar(gold, ruta)
            print(f"{pn:32s} " + (f"{mi:.4f}    {ma:.4f}" if mi is not None else f"ERROR {ma[:200]}"))


if __name__ == "__main__":
    main()
