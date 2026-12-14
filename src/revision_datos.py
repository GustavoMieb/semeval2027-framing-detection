"""Tres revisiones de calidad de datos antes del ajuste fino final (no usan etiquetas para decidir nada).

1. Idioma real de cada texto (langdetect, semilla fija) frente al idioma que indica su carpeta.
2. Ruido: URL, etiquetas HTML, caracteres de control/raros, párrafos casi sin letras, repetición de signos.
3. Duplicados: exactos (texto normalizado) y casi duplicados por similitud coseno de embeddings e5 multilingües,
   entre inglés y extras, dentro de los extras y dentro del inglés (ya agrupado por noticia).
Uso: python src/revision_datos.py
"""
import re
import sys
import unicodedata
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from langdetect import DetectorFactory, detect_langs

DetectorFactory.seed = 2718
RAIZ = Path(__file__).resolve().parent.parent
MAPA = {"EN": "en", "DE": "de", "FR": "fr", "IT": "it", "PL": "pl", "RU": "ru", "BG": "bg", "PT": "pt", "ES": "es",
        "GR": "el", "KA": "ka"}


def norm(t):
    t = unicodedata.normalize("NFKC", t).lower()
    return re.sub(r"\W+", " ", t).strip()


def idioma(t):
    try:
        r = detect_langs(t)
        return r[0].lang, r[0].prob
    except Exception:
        return "??", 0.0


def main():
    d = pd.read_csv(RAIZ / "resultados" / "colab" / "datos_finetune.csv")
    print(f"Párrafos: {len(d)}\n")

    print("== 1. Idioma detectado vs carpeta (solo textos de ≥ 40 caracteres; bulgaro/ruso y similares se confunden a veces)")
    largo = d[d.texto.str.len() >= 40].copy()
    det = largo.texto.map(idioma)
    largo["det"], largo["prob"] = [x[0] for x in det], [x[1] for x in det]
    largo["esperado"] = largo.idioma.map(MAPA)
    filas = []
    for i, g in largo.groupby("idioma"):
        ok = (g.det == g.esperado)
        otros = Counter(g.det[~ok]).most_common(3)
        filas.append((i, len(g), f"{ok.mean():.1%}", ", ".join(f"{k}:{v}" for k, v in otros)))
    print(pd.DataFrame(filas, columns=["carpeta", "textos", "coincide", "otros detectados (3 más comunes)"]).to_string(index=False))
    mal = largo[(largo.det != largo.esperado) & (largo.prob > 0.9)]
    print(f"Textos con idioma distinto y confianza > 0.9: {len(mal)} ({len(mal) / len(largo):.1%})")
    for _, r in mal.sample(min(6, len(mal)), random_state=2718).iterrows():
        print(f"   [{r.idioma}->{r.det}] {r.texto[:110]!r}")

    print("\n== 2. Ruido")
    pat = {"URL": r"https?://|www\.", "HTML/entidad": r"</?[a-zA-Z][^>]*>|&[a-z]+;|&#\d+;",
           "control/raros": r"[\x00-\x08\x0b\x0c\x0e-\x1f​﻿�]", "signos repetidos": r"([!?.\-_*#=~])\1{4,}"}
    filas = []
    for nombre, p in pat.items():
        m = d.texto.str.contains(p, regex=True)
        filas.append((nombre, int(m.sum()), f"{m.mean():.2%}", d.loc[m, "idioma"].value_counts().head(3).to_dict()))
    letras = d.texto.map(lambda t: sum(c.isalpha() for c in t) / max(len(t), 1))
    m = letras < 0.5
    filas.append(("<50 % letras", int(m.sum()), f"{m.mean():.2%}", d.loc[m, "idioma"].value_counts().head(3).to_dict()))
    m = d.texto.str.len() < 15
    filas.append(("< 15 caracteres", int(m.sum()), f"{m.mean():.2%}", d.loc[m, "idioma"].value_counts().head(3).to_dict()))
    print(pd.DataFrame(filas, columns=["tipo", "párrafos", "%", "idiomas (top 3)"]).to_string(index=False))
    for nombre, p in pat.items():
        ej = d[d.texto.str.contains(p, regex=True)].head(2)
        for _, r in ej.iterrows():
            print(f"   ej {nombre} [{r.idioma}]: {r.texto[:140]!r}")

    print("\n== 3. Duplicados")
    d["n"] = d.texto.map(norm)
    en, ex = d[d.idioma == "EN"], d[d.idioma != "EN"]
    ex_en = set(en.n) & set(ex.n)
    print(f"Textos normalizados idénticos entre inglés y extras: {len(ex_en)}")
    c = Counter(ex.n)
    rep = {k: v for k, v in c.items() if v > 1}
    print(f"Textos repetidos dentro de los extras: {len(rep)} textos distintos, {sum(rep.values())} párrafos involucrados")
    cuales = ex[ex.n.isin(rep)].groupby("n").agg(veces=("n", "size"), fuentes=("fuente", lambda s: sorted(set(s))))
    print(cuales.sort_values("veces", ascending=False).head(5).to_string(max_colwidth=60))
    # Ojo: mismo texto con etiquetas distintas
    lab = d.columns[9:23]
    if rep:
        dif = 0
        for k in rep:
            g = ex[ex.n == k]
            dif += len({tuple(r) for r in g[list(lab)].values}) > 1
        print(f"De esos, con etiquetas distintas entre copias: {dif} de {len(rep)}")

    # Casi duplicados por similitud de embeddings (e5 multilingüe, normalizados => producto punto = coseno)
    Ee = np.load(RAIZ / "resultados" / "multilingue" / "emb_e5-base_en.npy")
    Em = np.load(RAIZ / "resultados" / "multilingue" / "emb_e5-base_multi.npy")
    mu = pd.read_csv(RAIZ / "resultados" / "multilingue" / "corpus_multi.csv")
    S = Ee @ Em.T
    mx = S.max(1)
    print(f"Similitud coseno máxima de cada párrafo inglés con algún extra: mediana {np.median(mx):.3f}, p99 {np.percentile(mx, 99):.3f}")
    for u in (0.97, 0.95, 0.92):
        print(f"   inglés con ≥1 extra de similitud ≥ {u}: {(mx >= u).sum()}")
    i_top = np.argsort(-mx)[:4]
    en_t = pd.read_csv(RAIZ / "resultados" / "colab" / "corpus.csv").texto
    for i in i_top:
        j = S[i].argmax()
        print(f"   {mx[i]:.3f} | EN: {en_t[i][:90]!r}\n          | {mu.idioma[j]}: {mu.texto[j][:90]!r}")
    # Casi duplicados dentro de los extras (muestra: solo los pares entre fuentes distintas del mismo idioma sería costoso; se hace global)
    T = Em @ Em.T
    np.fill_diagonal(T, 0)
    pares = np.argwhere(np.triu(T) >= 0.97)
    print(f"Pares de extras con similitud ≥ 0.97: {len(pares)}")
    cruzados = sum(mu.fuente[i] != mu.fuente[j] for i, j in pares)
    print(f"   de ellos entre fuentes distintas: {cruzados}; con etiquetas distintas: "
          f"{sum(tuple(mu.loc[i, lab]) != tuple(mu.loc[j, lab]) for i, j in pares)}")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
