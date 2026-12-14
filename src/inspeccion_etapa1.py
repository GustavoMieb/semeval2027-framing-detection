"""Inspección de la etapa 1 (solo lectura): SemEval 2027 Task 9, Subtask 1, inglés.

Uso:  python -I src/inspeccion_etapa1.py
No entrena modelos ni modifica los archivos originales. Los zips deben estar
extraídos en datos_oficiales/ (ver docs/inspeccionInicial.md).
"""
import csv
import glob
import os
import re
import sys
from collections import Counter
from pathlib import Path

RAIZ = Path(__file__).resolve().parent.parent / "datos_oficiales" / "data-second-batch" / "data"
FUENTES = {
    "oct_EN": RAIZ / "training-second-batch-oct" / "EN",
    "trainB_EN": RAIZ / "initial-training-data" / "subtask1" / "SEMEVAL23_FRAMING_INITIAL_TRAIN-B" / "EN",
}
ETIQUETAS = [l.rstrip("\n") for l in open(
    RAIZ / "initial-training-data" / "subtask1" / "SEMEVAL23_FRAMING_INITIAL_TRAIN-B" / "labels.txt", encoding="utf-8")
    if l.strip()]


def leer_tsv(ruta):
    """Lee un TSV sin normalizar saltos de línea (newline='')."""
    with open(ruta, encoding="utf-8", newline="") as f:
        return f.read().split("\n")


def leer_anotaciones_doc(ruta):
    """Devuelve [(inicio, fin, [etiquetas])] de un archivo annotations-st1/<doc>.txt."""
    filas = []
    for linea in leer_tsv(ruta):
        linea = linea.rstrip("\r")
        if not linea:
            continue
        c = linea.split("\t")
        filas.append((int(c[0]), int(c[1]), [x for x in c[2:] if x]))
    return filas


def leer_agregado(ruta):
    """Lee subtask-1-annotations.txt: doc, ini, fin, etiquetas..."""
    filas = []
    for linea in leer_tsv(ruta):
        linea = linea.rstrip("\r")
        if not linea:
            continue
        c = linea.split("\t")
        filas.append((c[0], int(c[1]), int(c[2]), [x for x in c[3:] if x]))
    return filas


def leer_con_parrafos(ruta):
    """Lee subtask-1-annotations-with-paragraphs.txt: doc, ini, fin, etiquetas..., texto."""
    filas = []
    for linea in leer_tsv(ruta):
        linea = linea.rstrip("\r")
        if not linea:
            continue
        c = linea.split("\t")
        filas.append((c[0], int(c[1]), int(c[2]), [x for x in c[3:-1] if x], c[-1]))
    return filas


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    print("Etiquetas oficiales (labels.txt):", len(ETIQUETAS), ETIQUETAS)
    for nombre, d in FUENTES.items():
        print("\n" + "=" * 70, "\nFuente:", nombre, "\n", d)
        docs_ann = sorted(os.path.basename(p) for p in glob.glob(str(d / "annotations-st1" / "*.txt")))
        docs_raw = sorted(os.path.basename(p) for p in glob.glob(str(d / "raw-documents" / "*.txt")))
        print("docs en annotations-st1:", len(docs_ann), "| .txt en raw-documents:", len(docs_raw),
              "| coinciden:", docs_ann == docs_raw)
        print("prefijos de ID:", Counter(re.sub(r"\d+\.txt$", "", x) for x in docs_ann))

        agg = leer_agregado(d / "subtask-1-annotations.txt")
        par = leer_con_parrafos(d / "subtask-1-annotations-with-paragraphs.txt")
        print("filas agregado:", len(agg), "| filas con párrafos:", len(par))
        ids_agg = {a[0] for a in agg}
        print("docs distintos en agregado:", len(ids_agg), "| ids agregado que NO están en annotations-st1:",
              sorted(ids_agg - set(docs_ann))[:10], "| ids annotations-st1 ausentes del agregado:",
              sorted(set(docs_ann) - ids_agg)[:10])

        # Conteo de anotaciones por documento y comparación con el agregado
        por_doc = {x: leer_anotaciones_doc(d / "annotations-st1" / x) for x in docs_ann}
        n_par = sum(len(v) for v in por_doc.values())
        n_sin = sum(1 for v in por_doc.values() for f in v if not f[2])
        print(f"párrafos (annotations-st1): {n_par} | con etiqueta: {n_par - n_sin} | con lista vacía: {n_sin}")
        agg_set = {(a[0], a[1], a[2], tuple(a[3])) for a in agg}
        doc_set = {(k, f[0], f[1], tuple(f[2])) for k, v in por_doc.items() for f in v}
        print("agregado == union de annotations-st1:", agg_set == doc_set,
              "| solo en agregado:", len(agg_set - doc_set), "| solo en por-doc:", len(doc_set - agg_set))
        print("filas del agregado con ID distinto al de archivo, ejemplo:", sorted(agg_set - doc_set)[:2])

        # Distribución de etiquetas y número de etiquetas por párrafo
        cont = Counter(l for v in por_doc.values() for f in v for l in f[2])
        print("etiquetas fuera de labels.txt:", set(cont) - set(ETIQUETAS))
        for e in ETIQUETAS:
            print(f"   {e:48s}{cont[e]:5d}")
        print("nº de etiquetas por párrafo:", sorted(Counter(len(f[2]) for v in por_doc.values() for f in v).items()))

        # Verificación de offsets contra el texto original (sin normalizar)
        ok_excl = ok_incl = ok_ninguno = 0
        solapes = huecos_raros = 0
        ejemplos_mal = []
        for x in docs_raw:
            with open(d / "raw-documents" / x, encoding="utf-8", newline="") as f:
                texto = f.read()
            nl_crlf = texto.count("\r\n")
            anns = por_doc.get(x, [])
            for i, (a, b, et) in enumerate(anns):
                if i and a < anns[i - 1][1]:
                    solapes += 1
                if b > len(texto):
                    ok_ninguno += 1
                    if len(ejemplos_mal) < 3:
                        ejemplos_mal.append((x, a, b, len(texto)))
        print("párrafos con fin > longitud del texto:", ok_ninguno, ejemplos_mal, "| solapes:", solapes)

        # Coincidencia texto[ini:fin] con el párrafo del archivo with-paragraphs.
        # Categorías (excluyentes, en este orden): exacta / igual salvo espacios /
        # desplazada (el párrafo aparece en el crudo con otro inicio) / otra.
        cat = Counter()
        ejemplos = {}
        cache = {}
        for doc, a, b, et, txt in par:
            if doc not in cache:
                with open(d / "raw-documents" / doc, encoding="utf-8", newline="") as f:
                    cache[doc] = f.read()
            t = cache[doc]
            if t[a:b] == txt:
                k = "exacta (fin exclusivo)"
            elif " ".join(t[a:b].split()) == " ".join(txt.split()):
                k = "igual salvo espacios/saltos de línea"
            elif t.find(txt) >= 0:
                k = "desplazada: desfase %+d" % (t.find(txt) - a)
            else:
                k = "otra"
            cat[k.split(":")[0]] += 1
            ejemplos.setdefault(k.split(":")[0], []).append((doc, a, b, k))
        print("with-paragraphs vs raw[ini:fin]:", dict(cat))
        for k, v in ejemplos.items():
            if not k.startswith("exacta"):
                print("   ", k, "->", v[:3])

        # Párrafos con lista vacía: posición dentro del documento
        vacios_primero = sum(1 for v in por_doc.values() if v and not v[0][2])
        print("docs cuyo primer párrafo (título) tiene lista vacía:", vacios_primero)
        print("filas cuya única etiqueta es 'No framing':", sum(1 for a in agg if a[3] == ["No framing"]))

        # Comprobación: fin exclusivo y separadores entre párrafos
        sep = Counter()
        for x in docs_raw:
            anns = por_doc.get(x, [])
            with open(d / "raw-documents" / x, encoding="utf-8", newline="") as f:
                t = f.read()
            for i in range(1, len(anns)):
                sep[repr(t[anns[i - 1][1]:anns[i][0]])] += 1
        print("texto entre párrafos consecutivos (top):", sep.most_common(5))
        crlf = sum(1 for x in docs_raw if "\r\n" in open(d / "raw-documents" / x, encoding="utf-8", newline="").read())
        print("docs raw con CRLF:", crlf, "de", len(docs_raw))

        # Páginas que no cubren todo el documento y duplicados exactos de párrafo
        textos = Counter(p[4] for p in par)
        dups = {t: n for t, n in textos.items() if n > 1}
        print("textos de párrafo repetidos (exactos):", len(dups), "| ej:", [(t[:50], n) for t, n in list(dups.items())[:3]])
        print("párrafos con 1ª fila de cada doc (¿título?):", sum(1 for k, v in por_doc.items() if v and v[0][0] == 0))


if __name__ == "__main__":
    main()
