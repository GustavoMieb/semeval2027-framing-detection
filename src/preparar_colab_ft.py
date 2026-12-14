"""Arma el archivo único para el ajuste fino en Colab: inglés (con pliegue y grupo) + otros idiomas (solo entrenamiento).

Columnas: idioma, fuente, doc_id, inicio, fin, estado, pliegue, grupo, texto y las 14 etiquetas binarias.
Inglés: pliegue 0-4 (resultados/folds.csv) y grupo de noticias; extras: pliegue = -1, grupo = -1.
Salida: resultados/colab/datos_finetune.csv (derivado del corpus: uso privado, no subir a repositorios).
Uso: python src/preparar_colab_ft.py
"""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cargador import ETIQUETAS, RAIZ_PROYECTO  # noqa: E402
from tfidf_mejoras import preparar  # noqa: E402

COLS = ["idioma", "fuente", "doc_id", "inicio", "fin", "estado", "pliegue", "grupo", "texto"] + ETIQUETAS

if __name__ == "__main__":
    en = preparar()
    # El orden de `preparar()` es el de resultados/colab/corpus.csv (se comprueba al evaluar)
    en["idioma"] = "EN"
    mu = pd.read_csv(RAIZ_PROYECTO / "resultados" / "multilingue" / "corpus_multi.csv")
    mu["pliegue"] = -1
    mu["grupo"] = -1
    df = pd.concat([en[COLS], mu[COLS]], ignore_index=True)
    assert df.texto.notna().all() and (df.texto.str.strip() != "").all()
    df.to_csv(RAIZ_PROYECTO / "resultados" / "colab" / "datos_finetune.csv", index=False)
    print(df.groupby(["idioma"]).size().to_string(), "\nTotal:", len(df), "| inglés:", (df.idioma == "EN").sum(),
          "| pliegues:", sorted(df[df.idioma == "EN"].pliegue.unique()))
