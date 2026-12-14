"""Predice los encuadres (framing) de un párrafo de noticia EN INGLÉS con el modelo final guardado.

No entrena nada: carga los componentes de modelo_final/. Por defecto usa el mejor modelo (e5 multilingüe);
con --clasico usa el modelo interpretable TF-IDF y muestra palabras características de cada encuadre predicho.

Uso:
  python predecir.py "Your English paragraph here."
  echo "Your paragraph" | python predecir.py
  python predecir.py --clasico "Your English paragraph here."
  python predecir.py --probas "..."        # muestra la probabilidad de cada encuadre
Los ejemplos son solo demostración; no se usan para ajustar el modelo.
"""
import argparse
import sys
from pathlib import Path

import joblib
import numpy as np

DIRM = Path(__file__).resolve().parent / "modelo_final"


def _probas(modelo, X):
    P = np.zeros((X.shape[0], len(modelo["etiquetas"])))
    for j, m in enumerate(modelo["modelos"]):
        if m is not None:
            P[:, j] = m.predict_proba(X)[:, 1]
    return P


def predecir(texto, clasico=False):
    archivo = "tfidf_interpretable.joblib" if clasico else "e5_multilingue.joblib"
    modelo = joblib.load(DIRM / archivo)
    if clasico:
        X = modelo["vectorizador"].transform([texto])
    else:
        from sentence_transformers import SentenceTransformer
        enc = SentenceTransformer(modelo["encoder"], device="cpu")
        enc.max_seq_length = modelo["max_len"]
        X = enc.encode([modelo["prefijo"] + texto], normalize_embeddings=True)
    P = _probas(modelo, X)[0]
    u = modelo["umbral"]
    pred = [(modelo["etiquetas"][j], P[j]) for j in np.argsort(-P) if P[j] >= u]
    return pred, P, modelo


def main():
    ap = argparse.ArgumentParser(description="Predice encuadres de un párrafo en inglés.")
    ap.add_argument("texto", nargs="*", help="párrafo en inglés (o por entrada estándar)")
    ap.add_argument("--clasico", action="store_true", help="usar el modelo interpretable TF-IDF")
    ap.add_argument("--probas", action="store_true", help="mostrar la probabilidad de cada encuadre")
    a = ap.parse_args()
    texto = " ".join(a.texto).strip() or sys.stdin.read().strip()
    if not texto:
        print("Da un párrafo en inglés como argumento o por entrada estándar."); sys.exit(1)
    pred, P, modelo = predecir(texto, a.clasico)
    print(f'\nTexto: "{texto[:120]}{"..." if len(texto) > 120 else ""}"')
    print(f'Modelo: {"TF-IDF interpretable" if a.clasico else "e5 multilingüe"} (umbral {modelo["umbral"]:.2f})\n')
    if pred:
        print("Encuadres predichos:")
        for e, p in pred:
            linea = f"  - {e}  ({p:.2f})"
            if a.clasico and "lexico_top" in modelo:
                linea += f"   palabras típicas: {', '.join(modelo['lexico_top'][e][:6])}"
            print(linea)
    else:
        print("Encuadres predichos: ninguno (No framing / None)")
    if a.probas:
        print("\nProbabilidad por encuadre:")
        for j in np.argsort(-P):
            print(f"  {modelo['etiquetas'][j]:48s} {P[j]:.3f}")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
