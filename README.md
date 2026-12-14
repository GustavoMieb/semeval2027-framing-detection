# Detección de encuadres en noticias — SemEval 2027 Task 9 (Subtask 1, inglés)

Clasificación **multietiqueta a nivel de párrafo** de 14 encuadres (*framing*) en noticias en inglés. El proyecto
compara estrategias **clásicas e interpretables** (TF-IDF y un léxico de encuadres por log-momios) con el uso de
**datos anotados en otros idiomas** (transferencia translingüe con embeddings multilingües), y entrega un modelo
reutilizable. Todos los métodos comparten el mismo clasificador (regresión logística, una por encuadre) y el mismo
protocolo de validación por noticia, de modo que las diferencias que se miden se deben a la **representación** del
texto, no al clasificador.

Proyecto final de Procesamiento de Lenguaje Natural — Licenciatura en Ciencia de Datos, IIMAS, UNAM.
Equipo **SinGPU**: Gustavo Mier Basilio · Denzel Gael Cruz Prieto · Ashley Yael López Espinoza.

## Pregunta de investigación
¿Qué ayuda más a reconocer el encuadre con un corpus pequeño (1288 párrafos en inglés): una **señal léxica
interpretable** o **incorporar datos anotados en otros idiomas**? La comparación principal usa e5 multilingüe +
regresión logística, entrenando con *inglés* frente a *inglés + datos multilingües*, y evaluando **siempre solo en
inglés**: si el inglés mejora, es porque los otros idiomas transfieren.

## Resultados principales
Micro-F1 fuera de pliegue, configuración A (1288 párrafos, incluye los que no llevan encuadre — evaluación oficial):

| Representación | micro-F1 |
|---|---|
| Piso trivial | 0.17 |
| TF-IDF + regresión logística (referencia) | 0.295 |
| Léxico de encuadres (14 rasgos interpretables) | 0.272 |
| Embeddings congelados (bge + mpnet) | 0.345 |
| e5 multilingüe, solo inglés | 0.350 |
| **e5 multilingüe, inglés + otros idiomas** | **0.384** |

La mejora por datos multilingües (**+0.034**) es la única **estadísticamente firme**: prueba pareada por noticia,
IC95% [0.017, 0.051], presente en los 5/5 pliegues, y se sostiene tras controlar traducciones casi duplicadas.
El detalle, el análisis por etiqueta y el de errores están en el reporte (`reporte/reporte.pdf`).

## Aporte
Un **léxico de encuadres por log-momios con prior de Dirichlet** (Monroe, Colaresi & Quinn, 2008): para cada encuadre
estima qué palabras lo caracterizan y resume cada párrafo en **14 rasgos interpretables**. Casi iguala a TF-IDF (miles
de rasgos) con mil veces menos dimensiones, mejora las etiquetas raras y es una *caja de cristal*: para cada predicción
puede leerse qué palabras la empujaron hacia cada encuadre.

## Requisitos
- Python 3.13. Dependencias:
  ```
  pip install numpy pandas scikit-learn scipy matplotlib joblib
  pip install sentence-transformers torch        # embeddings y modelo e5
  pip install langdetect                          # solo para la revisión de datos
  ```
- No se necesita GPU para los resultados principales (los embeddings se calculan en CPU, unos minutos).
- Para compilar el reporte y la presentación: una distribución de LaTeX (p. ej. MiKTeX) con `latexmk`.

## Datos (no incluidos)
El corpus es de la competencia y **no se redistribuye**. Este repositorio contiene solo código, resultados agregados
(métricas, predicciones por párrafo y figuras) y los documentos del proyecto; **no incluye el texto del corpus ni los
embeddings**. Para reproducir desde cero hay que colocar los datos oficiales en `datos_oficiales/` (y la versión
revisada del 2º lote en `datos_revisados/`) con la estructura que espera `src/cargador.py`.

## Cómo reproducir (orden)
Ejecutar desde la raíz del proyecto:
```
python src/cargador.py              # verifica la carga del corpus (1288 párrafos)
python src/validacion.py            # escribe resultados/folds.csv (pliegues por noticia)
python src/embeddings_local.py      # bge-base y mpnet (inglés)
python src/embeddings_multi.py e5-base   # e5 multilingüe (inglés y extras)
python src/tfidf_cv.py              # referencia TF-IDF
python src/lexico_encuadres.py      # léxico de encuadres (interpretación)
python src/lexico_cv.py             # léxico como rasgos
python src/emb_cv.py                # embeddings congelados
python src/multi_cv.py e5-base 1.0  # datos multilingües (--excluir_solapados para el control)
python src/comparacion_pareada.py <oof_base.csv> <oof_nuevo.csv>   # prueba pareada
python src/figuras.py               # figuras del reporte y la presentación
python src/entrenar_final.py        # entrena y guarda modelo_final/
```

## Predicción con el modelo final
Tras `python src/entrenar_final.py`:
```
python predecir.py "A court ruled the detention law unconstitutional after prosecutors filed charges."
python predecir.py --clasico "The sanctions will cost the economy billions and hit trade."   # modelo interpretable
python predecir.py --probas "..."                                                            # probabilidad por encuadre
```
Devuelve los encuadres predichos (o «ninguno / None»). El modelo por defecto es el mejor (e5 multilingüe); `--clasico`
usa el modelo TF-IDF interpretable y muestra palabras típicas de cada encuadre. No reentrena: carga `modelo_final/`.

## Cuadernos (`notebooks/`)
Leen resultados guardados y no reentrenan. Orden narrativo:
- `01_exploracion_datos` — qué son los datos (offsets, vacíos) y exploración del corpus.
- `02_validacion_referencia_lexico` — pliegues por noticia y scorer, referencia TF-IDF y léxico de encuadres.
- `03_embeddings_y_multilingue` — embeddings congelados, datos multilingües y prueba pareada.
- `04_errores_y_modelo_final` — análisis de errores y modelo final reutilizable.

Se ejecutan con `jupyter nbconvert --execute`.

## Estructura
```
src/            scripts (carga, validación, modelos, léxico, figuras, entrenamiento final)
notebooks/      cuadernos narrativos 01–04 (leen resultados guardados)
resultados/     métricas, predicciones OOF y figuras (sin texto del corpus)
modelo_final/   modelos guardados (joblib) + metadata.json
reporte/        reporte.tex y reporte.pdf (formato ACL; acl.sty incluido)
presentacion/   presentacion.tex y presentacion.pdf
predecir.py     predictor de consola
```

## Notas
- Comparación homogénea: mismo clasificador (regresión logística *one-vs-rest*, `class_weight="balanced"`) y misma
  validación cruzada de 5 pliegues **por noticia** (sin fuga entre párrafos de una misma noticia). Métrica principal
  micro-F1, complementaria macro-F1, con `None` como clase (scorer oficial de la tarea).
- Semillas fijas (partición 1196, equipo 2718).
