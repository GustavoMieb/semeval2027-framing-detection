"""Genera los cuadernos 01, 03, 04, 05, 06 y 07 (el 02 ya existe). Los cuadernos solo LEEN resultados guardados y no reentrenan nada."""
from pathlib import Path

import nbformat as nbf

RAIZ = Path(__file__).resolve().parent.parent

PREAMBULO = '''
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
RAIZ = Path.cwd().parent          # los cuadernos se ejecutan desde notebooks/
sys.path.insert(0, str(RAIZ / "src"))
pd.set_option("display.width", 180)
pd.set_option("display.max_columns", 30)
'''


def nuevo():
    nb = nbf.v4.new_notebook()
    C = nb.cells
    return nb, (lambda s: C.append(nbf.v4.new_markdown_cell(s.strip()))), (lambda s: C.append(nbf.v4.new_code_cell(s.strip())))


def guardar(nb, nombre):
    nbf.write(nb, RAIZ / "notebooks" / nombre)
    print("escrito", nombre)


# ---------------------------------------------------------------- 01
nb, md, code = nuevo()
md("""
# 01 · Primer vistazo a los datos

Este cuaderno recoge lo primero que hicimos con el proyecto: abrir los archivos de la tarea, entender cómo vienen organizados y revisar si el texto y las anotaciones encajan. Todavía no hay ningún modelo.

La tarea es la Subtask 1 de SemEval 2027 Task 9: dado un párrafo de una noticia, decir cuáles de 14 encuadres (*frames*) aparecen. Nos quedamos con el inglés. Los archivos originales están intactos en la raíz del proyecto y extraídos en `datos_oficiales/`.
""")
code(PREAMBULO)
code("""
from cargador import cargar_corpus, ETIQUETAS
df = cargar_corpus()
print(len(df), "párrafos")
print(df.groupby("fuente").doc_id.nunique().rename("noticias").to_frame().join(
      df.groupby(["fuente", "estado"]).size().unstack(fill_value=0)))
""")
md("""
Tenemos dos fuentes de inglés. `oct_EN` es el lote nuevo (96 noticias en la versión revisada) y `trainB_EN` viene de la parte de entrenamiento inicial (54 noticias). Aunque los identificadores de `trainB_EN` empiezan con `EN_TEST_doc`, son datos de entrenamiento con etiquetas.

Lo que más nos llamó la atención es que en `oct_EN` hay 254 párrafos con la lista de etiquetas vacía y 6 marcados como `No framing`, mientras que `trainB_EN` no tiene ninguno. No encontramos en ningún documento de la tarea qué significa un párrafo vacío (¿sin encuadre?, ¿no anotado?). Más adelante veremos que esta duda afecta a casi todo lo demás.
""")
md("""
## ¿El texto que recortamos es el párrafo que dicen los archivos oficiales?
Cada anotación trae un inicio y un fin. Cortamos `texto[inicio:fin]` leyendo el archivo sin normalizar nada, y comparamos con el texto del archivo oficial `subtask-1-annotations-with-paragraphs.txt`.
""")
code("""
print(df.alineacion.value_counts().to_string())
df[df.alineacion.isin(["desplazada", "otra"])][["fuente", "doc_id", "inicio", "fin", "alineacion"]].head(12)
""")
md("""
De los 1288 párrafos, 1174 coinciden exactamente y 102 solo difieren en espacios. Hay 11 con el recorte corrido (el texto oficial aparece en el documento, pero no en esas posiciones) y 1 que no pudimos explicar. Los organizadores confirmaron después que ese archivo auxiliar está normalizado en espacios y solo debe estar contenido en los offsets, así que el texto bueno es el de los offsets. Más adelante los revisamos uno por uno. En 10 de los 12 casos, el texto del archivo con párrafos empieza 1 o 2 caracteres antes que nuestro recorte, de modo que a nosotros nos falta el comienzo de la primera palabra (por ejemplo «sraeli» en vez de «Israeli»). En los otros dos, el texto oficial difiere en el último carácter o en saltos de línea. Decidimos conservar los recortes originales, con los offsets oficiales, en todos los experimentos ya hechos, para que los identificadores no cambien; para la versión final se podría usar el texto del archivo con párrafos en estos 12 casos (0.9 % del inglés). No afirmamos que esto no afecte los resultados: solo comprobamos que el embedding de e5 cambia poco (coseno mínimo de 0.979 entre las dos versiones), no el efecto sobre el F1.
""")
md("""
## Un documento de ejemplo
""")
code("""
ej = df[df.doc_id == df.doc_id.iloc[0]]
for r in ej.itertuples():
    print(f"[{r.inicio}-{r.fin}] {r.estado:10s} {r.etiquetas}\\n    {r.texto[:150]!r}")
""")
md("""
## Lo que dejamos abierto
- Qué significan los vacíos y `No framing`. Tenemos un borrador de mensaje a los organizadores (`docs/mensaje_organizadores.md`).
- Si los datos tienen condiciones de uso: no las encontramos, así que no los subimos a ningún repositorio.

Los detalles de esta revisión están en `docs/inspeccionInicial.md`. El siguiente cuaderno (`02`) describe el corpus con más calma.
""")
guardar(nb, "01_inspeccion_inicial.ipynb")

# ---------------------------------------------------------------- 03
nb, md, code = nuevo()
md("""
# 03 · Cómo vamos a medir: pliegues por noticia y scorer oficial

Antes de entrenar nada quisimos tener claro cómo íbamos a decir si un modelo es bueno. Con 1288 párrafos no hay datos de sobra, así que cada decisión de evaluación importa.
""")
code(PREAMBULO)
code("""
from cargador import ETIQUETAS
from tfidf_mejoras import preparar
from tfidf_cv import puntuar
df = preparar()
print(len(df), "párrafos |", df.doc_id.nunique(), "noticias |", df.grupo.nunique(), "grupos de noticias")
""")
md("""
## Por qué agrupamos por noticia
Si repartimos los párrafos al azar entre entrenamiento y prueba, párrafos de la misma noticia quedarían de los dos lados y el modelo vería, en cierto modo, la noticia antes del examen. Por eso los pliegues se arman con noticias completas.

Además encontramos párrafos idénticos en tres pares de noticias (37/72, 13/21 y 25/64), con etiquetas que coinciden solo en parte. Para que un par así no quede partido entre entrenamiento y prueba, esas noticias forman un solo grupo (por eso hay menos grupos que noticias). En la versión antigua del corpus había un cuarto par (11/4) que desapareció al quitar los organizadores el documento 4.

Usamos 5 pliegues. La partición se eligió buscando equilibrio de etiquetas entre pliegues, sin mirar el rendimiento de ningún modelo; la semilla elegida fue 1196 (la del equipo es 2718, distinta de 42). En el corpus antiguo de 1301 párrafos esta semilla era 1057; al pasar a la versión revisada dejó de equilibrar y repetimos la búsqueda.
""")
code("""
t = df.groupby("pliegue").agg(párrafos=("doc_id", "size"), noticias=("doc_id", "nunique"),
                              vacíos_o_sin_framing=("estado", lambda s: (s != "etiquetado").sum()))
t
""")
code("""
df.groupby("pliegue")[ETIQUETAS].sum().T.rename_axis("etiqueta")
""")
md("""
Cada pliegue tiene entre 246 y 279 párrafos, pero el reparto de las etiquetas raras no es perfecto: `Cultural_identity` va de 5 a 19 ejemplos según el pliegue. La partición se eligió buscando, entre semillas candidatas, el mejor equilibrio de etiquetas, tamaño y vacíos, sin mirar el rendimiento de ningún modelo.
""")
md("""
## El scorer oficial
Usamos el código de evaluación del *starter kit*. Compara conjuntos de etiquetas por párrafo; si la lista está vacía cuenta como una clase más, `None`. La métrica principal es el micro-F1 y la complementaria el macro-F1.

Los organizadores confirmaron que una lista de encuadres vacía significa "sin encuadre" (clase `None`), así que esta es la interpretación oficial. Reportamos dos configuraciones:
- **A** (principal): los 1288 párrafos, con los vacíos y `No framing` como `None`.
- **B** (complementaria): solo los 1030 párrafos con al menos una etiqueta.

También calculamos un *macro14*, el macro-F1 solo sobre las 14 etiquetas, porque en B la clase `None` no tiene ejemplos y el scorer le regala un 1.0 que infla el macro.
""")
md("""
## ¿Qué obtiene un modelo que no sabe nada?
Antes de mirar modelos de verdad probamos cuatro respuestas triviales, para saber desde dónde partimos. La del azar usa la frecuencia de cada etiqueta (semilla 2718).
""")
code("""
def triviales(d):
    Y = d[ETIQUETAS].values
    rng = np.random.default_rng(2718)
    seg = ETIQUETAS.index("Security_and_defense")
    solo_seg = np.zeros_like(Y); solo_seg[:, seg] = 1
    casos = {"todo vacío": np.zeros_like(Y), "siempre las 14": np.ones_like(Y),
             "solo Security_and_defense": solo_seg, "azar según frecuencia": (rng.random(Y.shape) < Y.mean(0)).astype(int)}
    filas = []
    for nombre, P in casos.items():
        mi, ma, ma14 = puntuar(d, P)
        filas.append((nombre, mi, ma, ma14))
    return pd.DataFrame(filas, columns=["respuesta", "micro", "macro", "macro14"]).set_index("respuesta").round(3)

print("Configuración A (1288 párrafos)"); display(triviales(df))
print("Configuración B (1030 párrafos)"); display(triviales(df[df.estado == "etiquetado"].reset_index(drop=True)))
""")
md("""
En A el mejor caso trivial ronda 0.17 de micro-F1 y en B 0.20 (predecir las 14 etiquetas en todo párrafo). Cualquier modelo tiene que quedar claramente por encima de eso para que valga la pena.

Una cosa que notamos aquí: en B, "todo vacío" da cero porque no hay ningún párrafo vacío, y en A el macro de casi todas las respuestas triviales queda por debajo de 0.15. Esto nos sirve de referencia para los siguientes cuadernos.

## Cómo elegimos hiperparámetros
Usamos validación cruzada anidada: dentro de cada conjunto de entrenamiento hay una validación interna (3 pliegues por noticia) que elige el parámetro `C` y el umbral de decisión, también con el micro-F1 del scorer. El pliegue externo se usa una sola vez, para evaluar. Las predicciones de los 5 pliegues externos se juntan (*fuera de pliegue*, OOF) y de ahí salen las cifras que reportamos.
""")
guardar(nb, "03_validacion_y_scorer.ipynb")

# ---------------------------------------------------------------- 04
nb, md, code = nuevo()
md("""
# 04 · Primera referencia: TF-IDF y regresión logística

Empezamos por lo más simple que pudiera funcionar, para tener un punto de comparación honesto. Cada párrafo se convierte en un vector de TF-IDF (palabras y pares de palabras, mínimo 2 apariciones, frecuencia con escala logarítmica) y entrenamos una regresión logística por etiqueta, con pesos de clase balanceados. El umbral global y `C` se eligen con el protocolo del cuaderno 03.
""")
code(PREAMBULO)
code("""
from informes import resumen, tabla_por_etiqueta
resumen(RAIZ / "resultados" / "tfidf" / "resumen.csv", ("micro_OOF", "macro_OOF", "macro14_OOF", "micro_desv")).round(3)
""")
md("""
Con TF-IDF sale un micro-F1 de 0.295 en A y 0.347 en B. Esto supera a las respuestas triviales (0.17 y 0.20), pero no por mucho. La desviación entre pliegues es de unos 0.03. No la usamos como regla estadística, pero con solo 5 pliegues nos sirve de aviso: las diferencias pequeñas son inestables y, cuando importan, las respaldamos con una comparación pareada.
""")
md("""
## ¿Podemos mejorarlo fácilmente?
Probamos dos ideas con el mismo protocolo: un umbral distinto para cada etiqueta, y agregar contexto (posición del párrafo en la noticia y el TF-IDF del párrafo anterior y el siguiente).
""")
code("""
resumen(RAIZ / "resultados" / "tfidf_mejoras" / "resumen.csv", ("micro_OOF", "macro_OOF", "macro14_OOF", "micro_desv")).round(3)
""")
md("""
Ninguna ayudó. El umbral por etiqueta bajó el micro-F1 (A: de 0.295 a 0.257), seguramente porque con pocos ejemplos por etiqueta el umbral se ajusta al ruido de la validación interna. El contexto prácticamente no cambió nada (0.293 en A y 0.339 en B). Por eso nos quedamos con la versión simple como referencia.
""")
md("""
## Dónde falla
Miramos, etiqueta por etiqueta, cuántas veces el modelo la predice frente a cuántas veces aparece de verdad (configuración A).
""")
code("""
t = tabla_por_etiqueta(RAIZ / "resultados" / "tfidf" / "A_todo_con_None_predicciones_OOF.csv")
t.sort_values("F1").round(2)
""")
md("""
Lo más llamativo es que `Political` y `Security_and_defense` se predicen más de 500 veces cuando aparecen unas 215. Con pesos de clase balanceados y un umbral bajo, el modelo "apuesta" por las etiquetas frecuentes casi en cualquier párrafo. En el otro extremo, `Cultural_identity` y `Fairness_and_equality` salen con F1 cerca de cero.

También revisamos la coincidencia exacta del conjunto de etiquetas por párrafo: es de apenas 5.9 %. La tarea es difícil para este tipo de modelo, y esa dificultad no parece venir de un detalle de configuración.
""")
guardar(nb, "04_tfidf_referencia.ipynb")

# ---------------------------------------------------------------- 05
nb, md, code = nuevo()
md("""
# 05 · Embeddings congelados y ajustes sobre ellos

TF-IDF solo cuenta palabras. Probamos entonces representar cada párrafo con un modelo de lenguaje ya entrenado, sin tocar sus pesos (embeddings congelados), y entrenar encima el mismo tipo de clasificador. Usamos `bge-base-en-v1.5` y `all-mpnet-base-v2` (768 dimensiones cada uno), solos y concatenados. No teníamos GPU, así que los calculamos en CPU (unos 3 minutos por modelo).
""")
code(PREAMBULO)
code("""
from informes import resumen, tabla_por_etiqueta
resumen(RAIZ / "resultados" / "embeddings" / "resumen.csv").round(3)
""")
md("""
Los embeddings superan a TF-IDF en las dos configuraciones: de 0.295 a 0.345 en A y de 0.347 a 0.411 en B con la concatenación bge+mpnet. Entre bge, mpnet y su concatenación las diferencias son pequeñas y no las comparamos de forma pareada, así que elegimos la concatenación como referencia sin afirmar que sea mejor que usar uno solo.
""")
md("""
## Primeros ajustes
El análisis de errores del cuaderno anterior nos hizo sospechar dos cosas, y las probamos por separado y juntas:
- **A1**: los párrafos vacíos como ejemplos negativos podrían estar confundiendo al modelo, así que entrenamos solo con los etiquetados.
- **A2**: el modelo predice demasiadas etiquetas (unas 2 por párrafo), así que probamos quitar el peso de clases o limitar a 3 etiquetas por párrafo.
""")
code("""
resumen(RAIZ / "resultados" / "embeddings_mejoras" / "resumen.csv").round(3)
""")
md("""
Ninguna variante mejora de forma apreciable: todas quedan a menos de 0.01 de la base en micro-F1 (no hicimos comparaciones pareadas, y la dispersión entre pliegues es de 0.02 a 0.03). Entrenar sin los vacíos hace que el modelo prediga `None` bastante menos (47 contra 84 en A), pero el micro-F1 no sube. Quitar el peso de clases tampoco: aun así el modelo asigna unas 2 etiquetas por párrafo.

Nuestra interpretación, que es una hipótesis y no la comprobamos: con un clasificador débil, el umbral que maximiza el micro-F1 es bajo, porque recuperar más etiquetas compensa perder algo de precisión. Por eso limitar las etiquetas no ayuda. Nos quedamos con la variante base.
""")
md("""
## Comparación por etiqueta con TF-IDF (configuración A)
""")
code("""
tf = tabla_por_etiqueta(RAIZ / "resultados" / "tfidf" / "A_todo_con_None_predicciones_OOF.csv")
em = tabla_por_etiqueta(RAIZ / "resultados" / "embeddings" / "A_todo_con_None_bge_mpnet_predicciones_OOF.csv")
comp = pd.DataFrame({"F1 TF-IDF": tf.F1, "F1 embeddings": em.F1, "soporte": em.soporte,
                     "pred. TF-IDF": tf.predicha, "pred. embeddings": em.predicha})
comp.assign(mejora=comp["F1 embeddings"] - comp["F1 TF-IDF"]).sort_values("F1 embeddings").round(2)
""")
md("""
La mejora no es pareja. `Cultural_identity` pasa de 0.00 a 0.23 y `Fairness_and_equality` de 0.16 a 0.29, y las predicciones de `Political` y `Security_and_defense` bajan de más de 500 a unas 380-410. `Morality` sigue entre las más difíciles (F1 0.18) y `Economic` es la mejor (0.55). Aun así, la coincidencia exacta del conjunto de etiquetas es de solo 5 %.

Esto nos dejó con una pregunta clara: si los ajustes pequeños no ayudan, el límite parece ser la cantidad de datos (1288 párrafos). De ahí salió la idea del siguiente cuaderno.
""")
guardar(nb, "05_embeddings_y_ajustes.ipynb")

# ---------------------------------------------------------------- 06
nb, md, code = nuevo()
md("""
# 06 · ¿Ayudan los datos de otros idiomas?

Los archivos de la tarea incluyen párrafos anotados en otros idiomas. Si usamos un modelo que represente varios idiomas en el mismo espacio, esos ejemplos podrían ayudar a clasificar inglés. Esta es la pregunta que queremos responder: *¿cuánto aportan los datos de otros idiomas cuando el corpus en inglés es pequeño?*

Entrenamos con inglés más otros idiomas y evaluamos **solo en inglés**, con los mismos pliegues de siempre. Los extras nunca entran a la evaluación.
""")
code(PREAMBULO)
code("""
from cargador import ETIQUETAS
from cargador_multi import cargar_multi
mu = cargar_multi()
mu["n_etiquetas"] = mu[ETIQUETAS].sum(axis=1)
t = mu.groupby("fuente").agg(párrafos=("doc_id", "size"), vacíos=("estado", lambda s: (s == "vacio").sum()),
                             etiquetas_por_párrafo=("n_etiquetas", "mean"),
                             pct_multietiqueta=("n_etiquetas", lambda s: (s > 1).mean() * 100)).round(2)
display(t)
print("Total de párrafos extra:", len(mu))
""")
md("""
Hay 7803 párrafos extra (unas 6 veces el inglés), con las mismas 14 etiquetas. Todas las fuentes tienen párrafos con varias etiquetas (entre 1.0 y 1.8 etiquetas por párrafo en promedio, y entre 2 % y 64 % de párrafos multietiqueta según la fuente). Lo que sí distingue a los lotes es que `TRAIN-A` y `TRAIN-B` no tienen párrafos vacíos, mientras que `oct` (búlgaro y portugués, como el inglés) sí. Una versión anterior de este cuaderno y de nuestras notas decía que `TRAIN-A` y `TRAIN-B` tenían una sola etiqueta por párrafo; era un error de conteo en un script de comparación que leía solo la primera columna de etiquetas. El cargador y los datos de entrenamiento no estaban afectados.

## Revisión de calidad de los datos extra
Antes de entrenar revisamos tres cosas: que cada texto esté realmente en el idioma de su carpeta, que no haya ruido grave y que no haya duplicados entre los extras y el inglés (que inflarían la evaluación). La salida completa del script `src/revision_datos.py`:
""")
code("""
print((RAIZ / "docs" / "salida_revision_datos.txt").read_text(encoding="utf-8"))
""")
md("""
Lo que sacamos: el idioma coincide en casi todos los casos (el detector no conoce el georgiano, pero verificamos el alfabeto aparte), el ruido es mínimo y no hay textos idénticos entre los extras y el inglés. Una similitud máxima de 0.89 no basta para descartar traducciones, así que hicimos la revisión acotada de más abajo.

Algo que no esperábamos: dentro de los propios extras hay 139 textos repetidos y, en 74 de ellos, las copias tienen etiquetas diferentes. Es una señal más de que las anotaciones tienen bastante ruido o subjetividad (o de que la tarea es difícil de anotar de forma consistente), y de que no es razonable esperar números muy altos.

## Revisión acotada de posibles traducciones
Fijamos el criterio antes de mirar ningún F1: un par de párrafos es equivalente si el párrafo extra transmite el mismo contenido específico que el inglés (mismas cifras, nombres, lugares, fechas y citas), es decir, si es una traducción o una paráfrasis cercana. Compartir tema o suceso no basta. Generamos candidatos con la similitud de los embeddings multilingües (≥ 0.84), las cifras compartidas y las palabras capitalizadas compartidas, y leímos a mano los pares con más señales (42 pares de párrafos y las parejas de noticias con más párrafos coincidentes).
""")
code("""
cand = pd.read_csv(RAIZ / "resultados" / "multilingue" / "solapamientos_candidatos.csv")
conf = pd.read_csv(RAIZ / "resultados" / "multilingue" / "solapamientos_confirmados.csv")
print(f"Pares de párrafos candidatos (sim ≥ 0.84): {len(cand)} | párrafos ingleses involucrados: {cand.i_en.nunique()}")
conf[["doc_en", "fuente_extra", "doc_extra", "estado"]]
""")
md("""
Confirmamos una sola correspondencia: `EN_M_TRAIN_61` y `BG_M_TRAIN_71` son el mismo artículo en inglés y en búlgaro. Coinciden las cifras y los lugares (al menos 65 migrantes en Al Shuayrif, a 350 km de Trípoli; casi 50 cuerpos en dos fosas comunes, una en Kufra) y párrafos completos, como el de las organizaciones de derechos humanos. Afecta a 9 párrafos ingleses (0.7 %) y a 7 extra (0.09 %).

El resto de los candidatos que leímos comparten tema o suceso (la guerra en Gaza, las sanciones a Rusia, Bolsonaro y la neutralidad de Brasil, etc.) pero son artículos distintos, y con nuestro criterio no los tratamos como equivalentes. Los más dudosos son unas notas italianas que cubren el mismo suceso que una nota inglesa de Reuters sin ser su traducción.

La cobertura es limitada: revisamos solo candidatos con similitud alta, así que una traducción muy reescrita o de baja similitud pudo escaparse, y no garantizamos haberlas encontrado todas. Dejamos implementado un control en `multi_cv.py` (`--excluir_solapados`): el artículo extra no se usa para entrenar cuando su equivalente inglés está en el pliegue de prueba ni en la validación interna. Las corridas afectadas (las de «inglés + `oct`» e «inglés + todo») todavía no se repiten con ese control.

## Resultados
Usamos `multilingual-e5-base` (embeddings congelados) y la misma regresión logística. Probamos tres conjuntos de entrenamiento: solo inglés, inglés más el lote `oct` (búlgaro y portugués) e inglés más todo, y tres pesos para los ejemplos extra.
""")
code("""
filas = []
for w in ("1.0", "0.5", "0.2"):
    r = pd.read_csv(RAIZ / "resultados" / "multilingue" / f"resumen_e5-base_w{w}.csv")
    filas.append(r)
r = pd.concat(filas)
display(r.pivot_table(index=["config", "entrenamiento"], columns="peso_extras", values="micro_OOF").round(3))
display(r[r.peso_extras == 1.0][["config", "entrenamiento", "n_extra", "micro_OOF", "macro_OOF", "macro14_OOF", "micro_desv"]].round(3))
""")
md("""
Mientras más datos extra, mejor: con todos los idiomas pasamos de 0.350 a 0.384 en A y de 0.402 a 0.446 en B. El peso que le damos a los ejemplos extra casi no cambia el resultado (diferencias por debajo de 0.01), así que dejamos 1.0.

Como las diferencias son de pocos puntos y la desviación entre pliegues es de 0.01 a 0.03, no nos basta con comparar promedios. Hicimos una comparación pareada por pliegue y un *bootstrap* por noticia (500 remuestreos, semilla 2718) sobre la diferencia del micro-F1 global.
""")
code("""
from comparacion_pareada import main as comparar
for cn in ("A_todo_con_None", "B_solo_etiquetados"):
    print("=====", cn, ": solo inglés  ->  inglés + todo")
    comparar(RAIZ / "resultados" / "multilingue" / f"{cn}_en_e5-base_w1.0_OOF.csv",
             RAIZ / "resultados" / "multilingue" / f"{cn}_en_todo_e5-base_w1.0_OOF.csv")
""")
md("""
La ganancia promedio es de unos 3 puntos en A y algo más de 4 en B, y mejora en los 5 pliegues en ambas configuraciones. Los intervalos de confianza al 95 % no incluyen el cero (A: de +0.017 a +0.051; B: de +0.028 a +0.060), de modo que la mejora no parece producto del azar de los pliegues. Es moderada, y la medimos con un solo modelo de embeddings y un clasificador lineal; no sabemos si se mantiene con otros métodos.

Hay que leer estos intervalos con cuidado: reflejan solo el remuestreo de noticias sobre las predicciones ya guardadas, y no incluyen la variabilidad de volver a entrenar ni la de haber elegido qué experimentos probar. Además, ya habíamos visto los resultados fuera de pliegue de TF-IDF y de los embeddings en inglés cuando decidimos probar los datos multilingües, así que el proceso completo no es una selección independiente de ellos. La configuración A es nuestra evaluación principal; B es un análisis complementario y no lo presentamos como resultado principal por tener cifras más altas.
""")
guardar(nb, "06_datos_multilingues.ipynb")

# ---------------------------------------------------------------- 07
nb, md, code = nuevo()
md("""
# 07 · Ajuste fino de un modelo multilingüe

Hasta ahora el modelo de lenguaje estaba congelado. La siguiente pregunta natural es si ayuda dejar que se adapte a la tarea mientras entrena (*fine-tuning*). Esto necesita GPU. En Colab no conseguimos que nos asignaran una, y una de nuestras laptops tiene una RTX 500 Ada con 4 GB, que es poca memoria.

Por eso usamos `paraphrase-multilingual-MiniLM-L12-v2` (118 M de parámetros) y congelamos su matriz de palabras, que es la mayor parte de los parámetros. Entrenamos 5 épocas con tasa de aprendizaje 5e-5, lote de 16 y longitud máxima de 128 tokens, con inglés más todos los idiomas, y evaluamos con los mismos 5 pliegues. Dentro de cada pliegue apartamos un quinto de las noticias de entrenamiento en inglés para elegir la época y, con el scorer, el umbral.

El entrenamiento se hizo con `src/ft_local.py` en la laptop, sobre la versión del corpus **anterior** a la corrección de los organizadores. Por eso el MiniLM es un experimento secundario y no se recalculó sobre la data revisada; re-evaluarlo contra los pliegues nuevos no sería correcto.
""")
code(PREAMBULO)
code("""
from cargador import ETIQUETAS
from tfidf_mejoras import preparar
from tfidf_cv import puntuar
df = preparar()
LLAVE = ["doc_id", "inicio", "fin"]

def metricas(ruta):
    o = pd.read_csv(ruta)
    d = o[LLAVE].merge(df, on=LLAVE, how="left")
    return puntuar(d, o[["pred_" + e for e in ETIQUETAS]].values)

M = RAIZ / "resultados"
rutas = {
    "TF-IDF + LR": lambda c: M / "tfidf" / f"{c}_predicciones_OOF.csv",
    "Embeddings bge+mpnet + LR": lambda c: M / "embeddings" / f"{c}_bge_mpnet_predicciones_OOF.csv",
    "e5-base + LR, solo inglés": lambda c: M / "multilingue" / f"{c}_en_e5-base_w1.0_OOF.csv",
    "e5-base + LR, inglés + todo": lambda c: M / "multilingue" / f"{c}_en_todo_e5-base_w1.0_OOF.csv",
}
filas = []
for nombre, f in rutas.items():
    fila = {"método": nombre}
    for c, corto in (("A_todo_con_None", "A"), ("B_solo_etiquetados", "B")):
        mi, ma, ma14 = metricas(f(c))
        fila.update({f"{corto} micro": mi, f"{corto} macro14": ma14})
    filas.append(fila)
tabla = pd.DataFrame(filas).set_index("método").round(3)
tabla
""")
md("""
Esta es la tabla comparativa de los métodos recalculados sobre la versión revisada del corpus. La mejor opción es el e5 multilingüe entrenado con todos los idiomas (cuaderno 06).

El ajuste fino del MiniLM **no entra en esta tabla** porque se entrenó sobre la versión anterior del corpus y con los pliegues antiguos, antes de la corrección de los organizadores; re-evaluarlo contra los pliegues nuevos no sería correcto. Lo tratamos como experimento secundario y lo comentamos abajo. Recordatorio sobre B: los métodos lineales se entrenan sin los párrafos vacíos y la configuración A es la evaluación principal.
""")
md("""
El MiniLM ajustado **no supera** a los embeddings multilingües congelados. Medido sobre la versión pre-revisión del corpus (donde se entrenó), en A quedó prácticamente empatado con los embeddings (micro-F1 ≈ 0.37 frente a ≈ 0.38) y por debajo en B (≈ 0.40 frente a ≈ 0.45), y claramente peor en macro-F1 de las 14 etiquetas.

## ¿Dónde pierde?
En el análisis de errores de aquella corrida, `Fairness_and_equality` y `Public_opinion` salían casi en cero porque el modelo casi nunca las predecía (5 y 8 veces, contra 72 y 65 reales). Nuestra sospecha, que no llegamos a comprobar, es que la función de pérdida no pondera los ejemplos positivos y el modelo aprende a ignorar las etiquetas raras; la regresión logística de los embeddings sí usaba pesos de clase balanceados. Además, con longitud máxima de 128 tokens se recortaba el 13.5 % de los párrafos en inglés.

## Lo que sigue
El ajuste fino quedó **cerrado** como experimento adicional. Si se retomara, lo pendiente sería: ponderar los positivos (`--pos_weight`, ya implementado), subir la longitud máxima a 256, correr también solo con inglés para aislar el efecto del ajuste fino, y, si la memoria alcanza, probar XLM-R base con la matriz de palabras congelada, todo sobre la data revisada y los pliegues nuevos.

Con lo que tenemos, nuestra mejor opción sigue siendo los embeddings multilingües congelados entrenados con todos los idiomas (cuaderno 06).
""")
guardar(nb, "07_ajuste_fino.ipynb")

# ---------------------------------------------------------------- 08
nb, md, code = nuevo()
md("""
# 08 · Léxico de encuadres: una estrategia clásica e interpretable

Los cuadernos anteriores muestran que los ajustes pequeños no mueven el resultado y que el límite es el tamaño del corpus.
Aquí damos un paso distinto, más cercano a lo que vimos en clase: hacer **explícito el fenómeno** con una técnica léxica
interpretable. La idea es sencilla: para cada encuadre, ¿qué palabras lo caracterizan frente al resto de los párrafos?

Usamos la **razón de log-momios con prior informativo de Dirichlet** (Monroe, Colaresi & Quinn, 2008), una forma clásica
de selección de rasgos por categoría que regulariza las palabras poco frecuentes. El código está en
`src/lexico_encuadres.py`. Este cuaderno lee los resultados guardados.
""")
code(PREAMBULO)
md("""
## Palabras características de cada encuadre
Estimadas sobre los párrafos etiquetados en inglés (solo interpretación).
""")
code("""
import pandas as pd
top = pd.read_csv(RAIZ / "resultados" / "lexico" / "lexico_top_palabras.csv")
for _, r in top.iterrows():
    print(f"{r.encuadre:46s} {r.palabras_top}")
""")
md("""
Las palabras coinciden con la intuición del fenómeno: *Economic* se asocia a `billion, trade, economy`; *Legality* a
`court, law, justice`; *Crime_and_punishment* a `arrested, prison, murder`; *Health_and_safety* a `vaccine, hospitals`.
Esto es, a la vez, una comprobación de que el modelo mira lo razonable y una herramienta para el análisis de errores.

Dos matices honestos: por el tamaño del corpus, el léxico mezcla términos genéricos con **nombres propios del momento**
(entidades de las noticias), lo que lo hace frágil fuera de estos datos; y los encuadres definidos por el **tono o el
punto de vista** (Morality, Cultural_identity) carecen de palabras distintivas estables.
""")
md("""
## El léxico como 14 rasgos
Resumimos cada párrafo en 14 números (la media del *z* de sus palabras en cada encuadre) y los usamos como entrada de la
misma regresión logística, reestimando el léxico dentro de cada pliegue para no filtrar información. Comparamos con
TF-IDF puro y con la combinación de ambos.
""")
code("""
r = pd.read_csv(RAIZ / "resultados" / "lexico" / "resumen.csv")
r[["config", "variante", "micro_OOF", "macro_OOF", "macro14_OOF"]].round(3)
""")
md("""
Resultado, con el mismo protocolo de siempre:
- **Las 14 columnas del léxico, solas**, casi igualan a TF-IDF en micro-F1 (A: 0.272 vs 0.295; B: 0.337 vs 0.347), con
  miles de dimensiones menos.
- En **macro-F1 de las 14 etiquetas, el léxico supera a TF-IDF** (A: 0.251 vs 0.246; B: 0.305 vs 0.292), porque cada
  encuadre recibe un rasgo propio y las etiquetas raras salen beneficiadas.
- **Combinar** léxico y TF-IDF no mejora el micro-F1 (las dos señales son redundantes) pero mantiene la ventaja en macro.

La lectura es que una representación interpretable y compacta del fenómeno retiene casi toda la señal de encuadre. No
supera en micro-F1 a TF-IDF, pero lo iguala siendo mucho más explicable, que es justo lo que buscábamos.
""")
guardar(nb, "08_lexico_encuadres.ipynb")
