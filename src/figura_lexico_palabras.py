"""Figuras de ``palabras características por encuadre'' para la presentación (los 14 encuadres).

Lee el z (log-momios con prior de Dirichlet) de `resultados/lexico/lexico_z.csv` y dibuja DOS versiones:
  lexico_palabras_por_encuadre.pdf -> filtrada (sin nombres propios): vocabulario de encuadre generalizable.
  lexico_palabras_reales.pdf       -> real, sin filtrar: tal cual lo usa el modelo; los nombres propios /
                                      entidades se pintan de naranja para ver que parte de la señal es de tema.
Uso: python src/figura_lexico_palabras.py
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

RAIZ = Path(__file__).resolve().parent.parent
SALIDA = RAIZ / "presentacion" / "figuras" / "lexico_palabras_por_encuadre.pdf"
SALIDA_REAL = RAIZ / "presentacion" / "figuras" / "lexico_palabras_reales.pdf"

PETROLEO = "#23575A"
NARANJA = "#E1812C"
TINTA = "#222222"
GRIS = "#F3F1EC"

# Nombres propios / entidades / ruido a excluir (por el corpus pequeño, no son léxico de encuadre)
ENTIDADES = {
    "chernyshov", "nhs", "lazzarini", "unrwa", "israeli", "rwandan", "merkel", "cecot", "salvador",
    "britain", "european", "ice", "jenin", "pkk", "saf", "marines", "rsf", "nablus", "ajman", "mazou",
    "drc", "libya", "pope", "francis", "rumen", "radev", "ukrainians", "trump", "musk", "bannon", "maga",
    "carney", "modi", "iran", "erdogan", "turkey", "syria", "park", "docket", "chat", "fusionism", "thugs",
    "suspect", "library", "tank", "visitors", "edge", "instance", "ends", "taken", "issued", "rules",
    "separate", "neighbouring", "abroad", "designed", "extending", "control", "code", "value", "right",
    "private", "world", "access", "persons", "rebels", "settlers", "minerals", "rare", "advocates",
    "governorate", "bank", "hormuz", "india", "russia", "moscow", "january", "called",
}

# Nombre corto y legible para el título de cada panel
CORTO = {
    "Economic": "Economic",
    "Capacity_and_resources": "Capacity & resources",
    "Morality": "Morality",
    "Fairness_and_equality": "Fairness & equality",
    "Legality_Constitutionality_and_jurisprudence": "Legality",
    "Policy_prescription_and_evaluation": "Policy prescription",
    "Crime_and_punishment": "Crime & punishment",
    "Security_and_defense": "Security & defense",
    "Health_and_safety": "Health & safety",
    "Quality_of_life": "Quality of life",
    "Cultural_identity": "Cultural identity",
    "Public_opinion": "Public opinion",
    "Political": "Political",
    "External_regulation_and_reputation": "External regulation",
}


def _dibujar(z, encuadres, filtrar, titulo, salida):
    """Dibuja la cuadrícula 4x4. Si filtrar=True quita entidades; si no, las pinta de naranja."""
    plt.rcParams.update({"font.size": 8, "axes.edgecolor": "#CCCCCC"})
    fig, axes = plt.subplots(4, 4, figsize=(13, 8.5))
    fig.patch.set_facecolor(GRIS)
    axes = axes.ravel()

    for i, e in enumerate(encuadres):
        ax = axes[i]
        serie = z[e].sort_values(ascending=False)
        if filtrar:
            serie = serie[~serie.index.isin(ENTIDADES)]
        serie = serie.head(6)[::-1]   # 6 palabras más características
        # en la versión real, los nombres propios / entidades van en naranja
        colores = [NARANJA if (not filtrar and w in ENTIDADES) else PETROLEO for w in serie.index]
        ax.barh(range(len(serie)), serie.values, color=colores, height=0.72)
        ax.set_yticks(range(len(serie)))
        ax.set_yticklabels(serie.index, fontsize=8, color=TINTA)
        ax.set_title(CORTO.get(e, e), fontsize=9, color=NARANJA, fontweight="bold", pad=3)
        ax.set_facecolor(GRIS)
        ax.set_xticks([])
        for s in ("top", "right", "bottom"):
            ax.spines[s].set_visible(False)
        ax.tick_params(length=0)

    for j in range(len(encuadres), len(axes)):
        axes[j].axis("off")

    fig.suptitle(titulo, fontsize=12, color=PETROLEO, fontweight="bold", y=0.995)
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    fig.savefig(salida, facecolor=GRIS, bbox_inches="tight")
    plt.close(fig)
    print("Escrito:", salida)


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    z = pd.read_csv(RAIZ / "resultados" / "lexico" / "lexico_z.csv", index_col=0)
    encuadres = list(z.columns)
    _dibujar(z, encuadres, filtrar=True,
             titulo="Palabras más características de cada encuadre (log-momios; sin nombres propios)",
             salida=SALIDA)
    _dibujar(z, encuadres, filtrar=False,
             titulo="Las mismas palabras, SIN filtrar (reales): en naranja, los nombres propios que el modelo usa",
             salida=SALIDA_REAL)


if __name__ == "__main__":
    main()
