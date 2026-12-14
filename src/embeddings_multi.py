"""Embeddings multilingües congelados (no usan etiquetas) del inglés y de los demás idiomas, con el mismo modelo.

Salida en resultados/multilingue/: emb_<modelo>_en.npy (orden de resultados/colab/corpus.csv) y
emb_<modelo>_multi.npy (orden de corpus_multi.csv).
Uso: python src/embeddings_multi.py [e5-base] [bge-m3]
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sentence_transformers import SentenceTransformer

RAIZ = Path(__file__).resolve().parent.parent
# (identificador, prefijo requerido por el modelo)
MODELOS = {"e5-base": ("intfloat/multilingual-e5-base", "query: "), "bge-m3": ("BAAI/bge-m3", "")}

if __name__ == "__main__":
    pedidos = sys.argv[1:] or ["e5-base"]
    en = pd.read_csv(RAIZ / "resultados" / "colab" / "corpus.csv").texto.tolist()
    mu = pd.read_csv(RAIZ / "resultados" / "multilingue" / "corpus_multi.csv").texto.tolist()
    print(len(en), len(mu), "hilos:", torch.get_num_threads(), flush=True)
    for nombre in pedidos:
        ident, pref = MODELOS[nombre]
        m = SentenceTransformer(ident, device="cpu")
        m.max_seq_length = 256
        for tag, textos in (("en", en), ("multi", mu)):
            t0 = time.time()
            # Ordenar por longitud acelera en CPU; encode ya devuelve en el orden original
            E = m.encode([pref + t for t in textos], batch_size=32, normalize_embeddings=True, show_progress_bar=False)
            np.save(RAIZ / "resultados" / "multilingue" / f"emb_{nombre}_{tag}.npy", E.astype("float32"))
            print(nombre, tag, E.shape, f"{time.time() - t0:.0f} s", flush=True)
