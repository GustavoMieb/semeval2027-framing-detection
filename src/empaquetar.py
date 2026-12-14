"""Arma el ZIP de entrega con SOLO lo necesario (código, cuadernos, modelo y resultados).

Lista blanca: únicamente entran `src/`, `notebooks/`, `modelo_final/`, `resultados/` y `predecir.py`,
más los dos entregables finales en PDF (el artículo y la presentación).
NO entran: otros PDFs, documentación interna, archivos del corpus (texto o embeddings), cachés ni auxiliares.
Uso: python src/empaquetar.py   ->  entrega_PLN.zip
"""
import sys
import zipfile
from pathlib import Path

RAIZ = Path(__file__).resolve().parent.parent
SALIDA = RAIZ / "entrega_PLN.zip"

# Solo esto se empaqueta
INCLUIR_DIRS = ("src", "notebooks", "modelo_final", "resultados")
INCLUIR_ARCHIVOS = ("predecir.py", "README.md")
# Entregables finales en PDF que SÍ se adjuntan (únicos PDFs permitidos, por ruta exacta)
PDF_INCLUIDOS = {"reporte/reporte.pdf", "presentacion/presentacion.pdf"}

# Dentro de lo anterior, nunca entran estas carpetas/archivos
DIRS_EXCLUIDOS = {"__pycache__", ".git", ".ipynb_checkpoints"}
RUTAS_EXCLUIDAS = {"resultados/colab", "resultados/multilingue/corpus_multi.csv",
                   "resultados/multilingue/solapamientos_candidatos.csv"}
EXT_EXCLUIDAS = {".zip", ".npy", ".pdf", ".aux", ".log", ".fls", ".fdb_latexmk", ".out", ".toc",
                 ".nav", ".snm", ".synctex.gz", ".pyc"}


def excluir(rel: Path) -> bool:
    # Los dos entregables en PDF entran siempre (excepción explícita al veto de .pdf)
    if rel.as_posix() in PDF_INCLUIDOS:
        return False
    partes = set(rel.parts)
    if partes & DIRS_EXCLUIDOS:
        return True
    # Andamiaje interno (no es trabajo de análisis): generadores de notebooks,
    # el propio empaquetador y utilidades/infra de Colab.
    if rel.name.startswith("_"):
        return True
    if rel.name in {"empaquetar.py", "preparar_colab_ft.py"}:
        return True
    if rel.name.startswith("colab_") and rel.suffix == ".ipynb":
        return True
    r = rel.as_posix()
    if any(r == x or r.startswith(x + "/") for x in RUTAS_EXCLUIDAS):
        return True
    if rel.suffix in EXT_EXCLUIDAS:
        return True
    # cualquier corpus*.csv o datos_finetune*.csv con texto del corpus
    if rel.name.startswith("corpus") and rel.suffix == ".csv":
        return True
    if rel.name.startswith("datos_finetune"):
        return True
    return False


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    n, mb = 0, 0.0
    with zipfile.ZipFile(SALIDA, "w", zipfile.ZIP_DEFLATED) as z:
        rutas = []
        for d in INCLUIR_DIRS:
            rutas += sorted((RAIZ / d).rglob("*"))
        for a in INCLUIR_ARCHIVOS:
            rutas.append(RAIZ / a)
        for a in sorted(PDF_INCLUIDOS):
            rutas.append(RAIZ / a)
        for p in rutas:
            if not p.is_file():
                continue
            rel = p.relative_to(RAIZ)
            if excluir(rel):
                continue
            z.write(p, rel.as_posix())
            n += 1
            mb += p.stat().st_size / 1e6
    print(f"ZIP: {SALIDA.name} | {n} archivos | {mb:.1f} MB (sin comprimir)")
    # Comprobación: que no se haya colado texto del corpus, embeddings ni PDFs (salvo los dos entregables)
    with zipfile.ZipFile(SALIDA) as z:
        nombres = z.namelist()
        colados = [x for x in nombres
                   if (x.endswith(".npy") or (x.endswith(".pdf") and x not in PDF_INCLUIDOS))
                   or Path(x).name.startswith("corpus") or "datos_finetune" in x
                   or x.startswith(("datos_oficiales", "datos_revisados"))]
    print("Comprobación (debe estar vacío):", colados)
    print("Entregables PDF incluidos:", [x for x in nombres if x in PDF_INCLUIDOS])
    print("Carpetas de nivel superior:", sorted({x.split('/')[0] for x in nombres}))


if __name__ == "__main__":
    main()
