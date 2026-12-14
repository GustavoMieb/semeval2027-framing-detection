# News Framing Detection — SemEval 2027 Task 9 (Subtask 1, English)

Paragraph-level **multi-label classification** of 14 framing dimensions in English news. The project compares
**classical, interpretable** approaches (TF-IDF and a log-odds framing lexicon) against the use of **annotated data
in other languages** (cross-lingual transfer with multilingual embeddings), and ships a reusable model. Every method
shares the same classifier (one logistic regression per frame) and the same by-news validation protocol, so the
measured differences come from the **text representation**, not from the classifier.

Final project for Natural Language Processing — B.Sc. in Data Science, IIMAS, UNAM.
Team **SinGPU**: Gustavo Mier Basilio · Denzel Gael Cruz Prieto · Ashley Yael López Espinoza.

## Research question
With a small corpus (1288 English paragraphs), what helps more to recognize framing: an **interpretable lexical
signal**, or **adding annotated data in other languages**? The main comparison uses multilingual e5 + logistic
regression, training on *English* vs. *English + multilingual data*, and **always evaluating on English only**: if
English improves, it is because the other languages transfer.

## Main results
Out-of-fold micro-F1, configuration A (1288 paragraphs, including those with no frame — the official setting):

| Representation | micro-F1 |
|---|---|
| Trivial floor | 0.17 |
| TF-IDF + logistic regression (reference) | 0.295 |
| Framing lexicon (14 interpretable features) | 0.272 |
| Frozen embeddings (bge + mpnet) | 0.345 |
| Multilingual e5, English only | 0.350 |
| **Multilingual e5, English + other languages** | **0.384** |

The gain from multilingual data (**+0.034**) is the only **statistically firm** one: paired test by news,
95% CI [0.017, 0.051], present in 5/5 folds, and it holds after controlling for near-duplicate translations.
The full breakdown, per-label scores and error analysis are in the report (`reporte/reporte.pdf`).

## Contribution
A **framing lexicon via log-odds with a Dirichlet prior** (Monroe, Colaresi & Quinn, 2008): for each frame it
estimates the words that characterize it and summarizes every paragraph into **14 interpretable features**. It nearly
matches TF-IDF (thousands of features) with a thousand times fewer dimensions, improves the rare labels, and is a
*glass box*: for each prediction you can read which words pushed it toward each frame.

## Requirements
- Python 3.13. Dependencies:
  ```
  pip install numpy pandas scikit-learn scipy matplotlib joblib
  pip install sentence-transformers torch        # embeddings and the e5 model
  pip install langdetect                          # only for the data review
  ```
- No GPU is needed for the main results (embeddings run on CPU in a few minutes).
- To build the report and the slides: a LaTeX distribution (e.g. MiKTeX) with `latexmk`.

## Data (not included)
The corpus belongs to the shared task and is **not redistributed**. This repository contains only code, aggregate
results (metrics, per-paragraph predictions and figures) and the project documents; it does **not** include the
corpus text or the embeddings. To reproduce from scratch, place the official data under `datos_oficiales/` (and the
revised 2nd batch under `datos_revisados/`) with the layout expected by `src/cargador.py`.

## How to reproduce (order)
Run from the project root:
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
Returns the predicted frames (or "none / None"). The default model is the best one (multilingual e5); `--clasico`
uses the interpretable TF-IDF model and shows typical words per frame. It does not retrain: it loads `modelo_final/`.

## Notebooks (`notebooks/`)
They read saved results and do not retrain. Narrative order:
- `01_exploracion_datos` — what the data is (offsets, empties) and corpus exploration.
- `02_validacion_referencia_lexico` — by-news folds and scorer, TF-IDF reference and framing lexicon.
- `03_embeddings_y_multilingue` — frozen embeddings, multilingual data and the paired test.
- `04_errores_y_modelo_final` — error analysis and the reusable final model.

Run them with `jupyter nbconvert --execute`.

## Layout
```
src/            scripts (loading, validation, models, lexicon, figures, final training)
notebooks/      narrative notebooks 01–04 (read saved results)
resultados/     metrics, OOF predictions and figures (no corpus text)
modelo_final/   saved models (joblib) + metadata.json
reporte/        reporte.tex and reporte.pdf (ACL format; acl.sty included)
presentacion/   presentacion.tex and presentacion.pdf
predecir.py     console predictor
```

## Notes
- Homogeneous comparison: same classifier (one-vs-rest logistic regression, `class_weight="balanced"`) and the same
  5-fold cross-validation **by news** (no leakage between paragraphs of the same article). Primary metric micro-F1,
  complementary macro-F1, with `None` as a class (the task's official scorer).
- Fixed seeds (split 1196, team 2718).
- The report, the slides and the code comments are written in Spanish; the news corpus is in English.
