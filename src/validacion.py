"""Validación por noticia: grupos de noticias que comparten párrafos + pliegues estratificados.

Uso:  python src/validacion.py    (escribe resultados/folds.csv y muestra un resumen)
Semilla fija del equipo: 2718 (distinta de 42).
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cargador import cargar_corpus, ETIQUETAS, RAIZ_PROYECTO  # noqa: E402

SEMILLA = 2718
N_PLIEGUES = 5


def grupos_de_noticias(df):
    """Une noticias que comparten al menos un párrafo idéntico (unión-búsqueda)."""
    padre = {d: d for d in df.doc_id.unique()}

    def raiz(x):
        while padre[x] != x:
            padre[x] = padre[padre[x]]
            x = padre[x]
        return x

    clave = df.texto.map(lambda s: " ".join(s.split()))
    for _, docs in df.groupby(clave).doc_id:
        docs = sorted(set(docs))
        for d in docs[1:]:
            padre[raiz(d)] = raiz(docs[0])
    return df.doc_id.map(raiz)


def asignar_pliegues(df, semilla=None):
    semilla = SEMILLA if semilla is None else semilla
    df = df.copy()
    df["grupo"] = grupos_de_noticias(df)
    # Estrato por párrafo: etiqueta más rara que tenga (o 'None'); ayuda a repartir las raras
    frec = df[ETIQUETAS].sum()
    def estrato(fila):
        et = [e for e in ETIQUETAS if fila[e]]
        return min(et, key=lambda e: frec[e]) if et else "None"
    y = df.apply(estrato, axis=1)
    df["pliegue"] = -1
    sgkf = StratifiedGroupKFold(n_splits=N_PLIEGUES, shuffle=True, random_state=semilla)
    for k, (_, test) in enumerate(sgkf.split(df, y, groups=df.grupo)):
        df.iloc[test, df.columns.get_loc("pliegue")] = k
    return df


def desbalance(df):
    """Menor es mejor: desviación de la proporción por pliegue (etiquetas, tamaño y vacíos)."""
    tot = df[ETIQUETAS].sum()
    por = df.groupby("pliegue")[ETIQUETAS].sum() / tot
    tam = df.groupby("pliegue").size() / len(df)
    vac = df.assign(v=(df.estado == "vacio")).groupby("pliegue").v.sum()
    return float(por.std().mean() + tam.std() + (vac / vac.sum()).std())


def mejor_semilla(df, candidatas=range(1000, 1300)):
    """Elige la semilla de partición con menor desbalance (solo diseño de la validación)."""
    return min(candidatas, key=lambda s: desbalance(asignar_pliegues(df, s)))


SEMILLA_PARTICION = 1196  # resultado de mejor_semilla(cargar_corpus()) sobre el corpus REVISADO (desbalance 0.080).
# Antes era 1057, elegida igual sobre el corpus antiguo de 1301 párrafos; al pasar a la versión revisada (1288) dejó de
# equilibrar (desbalance 0.206, pliegues de 192 a 382), así que se repitió la búsqueda model-free. Fijada para reproducibilidad.

if __name__ == "__main__":
    df0 = cargar_corpus()
    if "--buscar" in sys.argv:
        print("mejor semilla:", mejor_semilla(df0)); sys.exit()
    df = asignar_pliegues(df0, SEMILLA_PARTICION)
    print("desbalance:", round(desbalance(df), 4), "| con semilla", SEMILLA, ":", round(desbalance(asignar_pliegues(df0)), 4))
    # Comprobaciones: ninguna noticia en dos pliegues; ningún grupo repartido
    assert df.groupby("doc_id").pliegue.nunique().max() == 1
    assert df.groupby("grupo").pliegue.nunique().max() == 1
    print("Grupos de noticias con más de una noticia:")
    g = df.groupby("grupo").doc_id.nunique(); print(g[g > 1])
    print("\nNoticias / párrafos por pliegue y fuente:")
    print(df.groupby(["pliegue", "fuente"]).agg(noticias=("doc_id", "nunique"), parrafos=("doc_id", "size")).unstack())
    print("\nPárrafos por pliegue y estado:")
    print(pd.crosstab(df.pliegue, df.estado))
    print("\nPárrafos por etiqueta en cada pliegue:")
    print(df.groupby("pliegue")[ETIQUETAS].sum().T)
    salida = RAIZ_PROYECTO / "resultados"
    salida.mkdir(exist_ok=True)
    df[["fuente", "doc_id", "inicio", "fin", "grupo", "pliegue"]].to_csv(salida / "folds.csv", index=False)
    print("\nEscrito:", salida / "folds.csv")
