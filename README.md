# News Framing Detection — more words or more languages?

![Python](https://img.shields.io/badge/Python-3.13-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-F7931E?logo=scikitlearn&logoColor=white)
![sentence-transformers](https://img.shields.io/badge/sentence--transformers-embeddings-6250d6)
![SemEval](https://img.shields.io/badge/SemEval-2027%20Task%209-8A2BE2)
![License](https://img.shields.io/badge/License-MIT-green)
[![nbviewer](https://img.shields.io/badge/render-nbviewer-F37726?logo=jupyter&logoColor=white)](https://nbviewer.org/github/GustavoMieb/semeval2027-framing-detection/blob/main/notebooks/01_exploracion_datos.ipynb)

**Team SinGPU** — Gustavo Mier Basilio · Denzel Gael Cruz Prieto · Ashley Yael López Espinoza
Final project, Natural Language Processing — B.Sc. in Data Science, IIMAS, UNAM.

The same news story can be told as a question of *economics*, of *crime*, of *morality*. That editorial angle is the
**frame**, and SemEval 2027 Task 9 asks a model to tag each paragraph with any of **14 frames** (or none). We have a
small English corpus (1288 paragraphs) and one honest question: what helps more — squeezing a better **interpretable
signal** out of the English words, or **borrowing annotated data from other languages**? We answer it with a controlled
experiment where every method shares the same classifier and the same validation, so the only thing that changes is how
the text is represented.

![Micro-F1 of every method against the trivial floor](assets/comparacion_metodos.png)

## Results

Out-of-fold micro-F1, configuration A (1288 paragraphs, including those with no frame — the official setting):

| Representation | micro-F1 |
|---|---:|
| Trivial floor | 0.17 |
| TF-IDF + logistic regression (reference) | 0.295 |
| Framing lexicon — 14 interpretable features | 0.272 |
| Frozen embeddings (bge + mpnet) | 0.345 |
| Multilingual e5, English only | 0.350 |
| **Multilingual e5, English + other languages** | **0.384** |

### The honest headline

The absolute numbers are modest — and that is the point. On a corpus this small, where even humans agree on the exact
label set only ~5–6 % of the time, no representation runs away with it. What *is* clean is the comparison:
**adding data in other languages gives the only statistically firm gain** (+0.034; paired test by news, 95 % CI
[0.017, 0.051]; present in all 5/5 folds), and it **survives a control for near-duplicate translations** — so it is real
cross-lingual transfer, not a leak. We also show *why* the task is hard: with few examples the models partly learn the
news **topic** (proper nouns, places) rather than the **frame**, and multilingual data helps precisely because it
dilutes that confound.

![Micro-F1 as multilingual data is added](assets/curva_multilingue.png)

## Contribution — a glass-box framing lexicon

Our own method is a **framing lexicon via log-odds with a Dirichlet prior** (Monroe, Colaresi & Quinn, 2008). For each
frame it estimates which words characterize it — a z-score that only rewards evidence it is confident about — and
summarizes every paragraph into **14 interpretable features**. It nearly matches TF-IDF (thousands of features) with a
thousand times fewer dimensions, and improves the rare labels. Above all it is a *glass box*: for any prediction you can
read the exact words that pushed it toward each frame.

![Why the model predicted a given frame, feature by feature](assets/explicacion_local.png)

## Why multilingual transfer works

A multilingual encoder (e5) places every language in **one shared space**: a paragraph about crime in Bulgarian lands
near its English counterpart. That is what lets a logistic regression trained with Bulgarian or Portuguese examples help
on English — even though we **always evaluate on English only**.

![English and other languages mixed in one embedding space](assets/mapa_idiomas.png)

## Method in one picture

All methods share the same classifier and the same by-news cross-validation; only the representation changes.

```mermaid
flowchart LR
    T["Paragraph<br/>(English)"] --> R{Representation}
    R -->|TF-IDF| C["14 logistic regressions<br/>one per frame<br/>(class-weight balanced)"]
    R -->|"Framing lexicon<br/>14 log-odds features"| C
    R -->|"Frozen embeddings<br/>bge · mpnet · e5"| C
    C --> E["5-fold CV by news<br/>micro-F1 / macro-F1"]
```

For the cross-lingual experiment the training set is *English + other languages*, but the evaluation fold is **always
English only** — if English improves, the other languages transferred.

## Requirements
```
pip install numpy pandas scikit-learn scipy matplotlib joblib
pip install sentence-transformers torch        # embeddings and the e5 model
pip install langdetect                          # only for the data review
```
No GPU is needed for the main results (embeddings run on CPU in a few minutes). To build the report and slides: a LaTeX
distribution (e.g. MiKTeX) with `latexmk`.

## How to reproduce
```
python src/cargador.py              # checks the corpus load (1288 paragraphs)
python src/validacion.py            # writes resultados/folds.csv (by-news folds)
python src/embeddings_local.py      # bge-base and mpnet (English)
python src/embeddings_multi.py e5-base   # multilingual e5 (English and extras)
python src/tfidf_cv.py              # TF-IDF reference
python src/lexico_encuadres.py      # framing lexicon (interpretation)
python src/lexico_cv.py             # lexicon as features
python src/emb_cv.py                # frozen embeddings
python src/multi_cv.py e5-base 1.0  # multilingual data (--excluir_solapados for the control)
python src/comparacion_pareada.py <oof_base.csv> <oof_nuevo.csv>   # paired test
python src/figuras.py               # figures for the report and the slides
python src/entrenar_final.py        # trains and saves modelo_final/
```

## Prediction with the final model
After `python src/entrenar_final.py`:
```
python predecir.py "A court ruled the detention law unconstitutional after prosecutors filed charges."
python predecir.py --clasico "The sanctions will cost the economy billions and hit trade."   # interpretable model
python predecir.py --probas "..."                                                            # probability per frame
```
Returns the predicted frames (or "none / None"). The default model is the best one (multilingual e5); `--clasico` uses
the interpretable TF-IDF model and shows typical words per frame. It does not retrain: it loads `modelo_final/`.

## Notebooks (`notebooks/`)
They read saved results and do not retrain. Narrative order:
`01_exploracion_datos` (the data: offsets, empties, exploration) ·
`02_validacion_referencia_lexico` (by-news folds, scorer, TF-IDF reference and the lexicon) ·
`03_embeddings_y_multilingue` (frozen embeddings, multilingual data, paired test) ·
`04_errores_y_modelo_final` (error analysis and the final model).

## Layout
```
src/            scripts (loading, validation, models, lexicon, figures, final training)
notebooks/      narrative notebooks 01–04 (read saved results)
resultados/     metrics, OOF predictions and figures (no corpus text)
modelo_final/   saved models (joblib) + metadata.json
reporte/        reporte.tex and reporte.pdf (ACL format; acl.sty included)
presentacion/   presentacion.tex and presentacion.pdf
assets/         figures used in this README
predecir.py     console predictor
```

## Data (not included)
The corpus belongs to the shared task and is **not redistributed**. This repository ships only code, aggregate results
(metrics, per-paragraph predictions and figures) and the project documents — never the corpus text or the embeddings.
To reproduce from scratch, place the official data under `datos_oficiales/` (and the revised 2nd batch under
`datos_revisados/`) with the layout expected by `src/cargador.py`.

## Notes
- Homogeneous comparison: same classifier (one-vs-rest logistic regression, `class_weight="balanced"`) and the same
  5-fold cross-validation **by news** (no leakage between paragraphs of the same article). Primary metric micro-F1,
  complementary macro-F1, with `None` as a class (the task's official scorer). Fixed seeds (split 1196, team 2718).
- The report, the slides and the code comments are in Spanish; the news corpus is in English.
