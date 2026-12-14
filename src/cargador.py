"""Cargador único de los datos en inglés (Subtask 1) a partir de los archivos originales.

Lee las anotaciones por documento y el texto crudo SIN normalizar (newline=''),
y conserva trazabilidad: fuente, documento, orden, inicio y fin originales.
Cada párrafo recibe un estado de anotación y una marca de alineación con el
archivo oficial `subtask-1-annotations-with-paragraphs.txt`.

Uso:  from cargador import cargar_corpus, ETIQUETAS
"""
from pathlib import Path

import pandas as pd

RAIZ_PROYECTO = Path(__file__).resolve().parent.parent
RAIZ_DATOS = RAIZ_PROYECTO / "datos_oficiales" / "data-second-batch" / "data"
# Versión revisada del 2º lote (subida por los organizadores el 2026-11-11):
# se quitó EN_M_TRAIN_4.txt y los 6 'No framing' pasaron a vacío. Solo cambió el inglés de `oct`;
# oct_BG, oct_PT y el 1er lote (TRAIN-A/B) son idénticos, por lo que se siguen leyendo de RAIZ_DATOS.
RAIZ_REVISADA = RAIZ_PROYECTO / "datos_revisados" / "data"
FUENTES = {
    "oct_EN": RAIZ_REVISADA / "training-second-batch-oct-revised" / "EN",
    "trainB_EN": RAIZ_DATOS / "initial-training-data" / "subtask1"
    / "SEMEVAL23_FRAMING_INITIAL_TRAIN-B" / "EN",
}
ETIQUETAS = [
    l.strip() for l in open(
        RAIZ_DATOS / "initial-training-data" / "subtask1" / "SEMEVAL23_FRAMING_INITIAL_TRAIN-B" / "labels.txt",
        encoding="utf-8") if l.strip()
]

# Estados de anotación (se mantienen separados; su equivalencia está sin resolver)
ESTADO_ETIQUETADO = "etiquetado"   # al menos una de las 14 etiquetas oficiales
ESTADO_VACIO = "vacio"             # lista vacía en el archivo oficial
ESTADO_NO_FRAMING = "no_framing"   # etiqueta explícita 'No framing' (no está en labels.txt)


def _leer(ruta):
    with open(ruta, encoding="utf-8", newline="") as f:
        return f.read()


def _estado(etiquetas):
    if not etiquetas:
        return ESTADO_VACIO
    if etiquetas == ["No framing"]:
        return ESTADO_NO_FRAMING
    return ESTADO_ETIQUETADO


def _alineacion(raw_slice, oficial, raw):
    """Compara raw[inicio:fin] con el párrafo del archivo with-paragraphs."""
    if raw_slice == oficial:
        return "exacta"
    if " ".join(raw_slice.split()) == " ".join(oficial.split()):
        return "espacios"
    if oficial and raw.find(oficial) >= 0:
        return "desplazada"
    return "otra"


def cargar_corpus():
    """Devuelve un DataFrame con un renglón por párrafo anotado."""
    filas = []
    for fuente, d in FUENTES.items():
        # Texto oficial del párrafo, indexado por (doc, inicio, fin)
        oficial = {}
        for linea in _leer(d / "subtask-1-annotations-with-paragraphs.txt").split("\n"):
            linea = linea.rstrip("\r")
            if linea:
                c = linea.split("\t")
                oficial[(c[0], int(c[1]), int(c[2]))] = c[-1]
        for ruta in sorted((d / "annotations-st1").glob("*.txt")):
            doc = ruta.name
            raw = _leer(d / "raw-documents" / doc)
            anns = [l.rstrip("\r").split("\t") for l in _leer(ruta).split("\n") if l.rstrip("\r")]
            for orden, c in enumerate(anns):
                ini, fin = int(c[0]), int(c[1])
                etiquetas = [x for x in c[2:] if x]
                texto = raw[ini:fin]
                ofi = oficial.get((doc, ini, fin))
                filas.append({
                    "fuente": fuente, "doc_id": doc, "orden": orden, "n_parrafos_doc": len(anns),
                    "inicio": ini, "fin": fin, "etiquetas": etiquetas,
                    "estado": _estado(etiquetas),
                    "texto": texto,                      # raw[inicio:fin], sin normalizar
                    "texto_oficial": ofi,                # texto del archivo with-paragraphs
                    "alineacion": _alineacion(texto, ofi, raw) if ofi is not None else "sin_fila_oficial",
                })
    df = pd.DataFrame(filas)
    # Matriz binaria de las 14 etiquetas (0 para vacío y No framing)
    for e in ETIQUETAS:
        df[e] = df["etiquetas"].apply(lambda l: int(e in l))
    return df


if __name__ == "__main__":
    df = cargar_corpus()
    print(df.groupby(["fuente", "estado"]).size())
    print(df["alineacion"].value_counts())
    print(df.groupby("fuente")["doc_id"].nunique())
