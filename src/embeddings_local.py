"""Calcula embeddings congelados de cada párrafo (mismo orden que resultados/colab/corpus.csv).

Equivalente local del notebook de Colab. No usa etiquetas. Salida: resultados/colab/emb_<modelo>.npy
Uso: python src/embeddings_local.py [bge-base] [mpnet]
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sentence_transformers import SentenceTransformer

RAIZ = Path(__file__).resolve().parent.parent
MODELOS = {"bge-base": "BAAI/bge-base-en-v1.5", "mpnet": "sentence-transformers/all-mpnet-base-v2"}

if __name__ == "__main__":
    pedidos = sys.argv[1:] or list(MODELOS)
    df = pd.read_csv(RAIZ / "resultados" / "colab" / "corpus.csv")
    print(df.shape, "textos vacíos:", df.texto.isna().sum(), "| hilos:", torch.get_num_threads(), flush=True)
    for nombre in pedidos:
        t0 = time.time()
        m = SentenceTransformer(MODELOS[nombre], device="cpu")
        m.max_seq_length = 256
        E = m.encode(df.texto.tolist(), batch_size=32, normalize_embeddings=True, show_progress_bar=False)
        np.save(RAIZ / "resultados" / "colab" / f"emb_{nombre}.npy", E.astype("float32"))
        print(nombre, E.shape, f"{time.time() - t0:.0f} s", flush=True)
