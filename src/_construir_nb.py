"""Genera notebooks/02_exploracion_corpus.ipynb (las interpretaciones se agregan tras ejecutarlo)."""
import nbformat as nbf

nb = nbf.v4.new_notebook()
C = []
md = lambda s: C.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: C.append(nbf.v4.new_code_cell(s.strip()))

md("""
# 02 · Exploración del corpus (inglés, Subtask 1)

Etapa 2 del proyecto. Describimos el corpus con el cargador `src/cargador.py`, que lee los archivos originales sin normalizar el texto y conserva fuente, documento, inicio y fin de cada párrafo. **No entrenamos modelos.** Los textos del corpus se muestran en inglés; las interpretaciones son nuestras y se apoyan en las salidas de este notebook.

Tenemos dos fuentes de inglés: `oct_EN` (lote de octubre) y `trainB_EN` (primer lote, carpeta TRAIN-B).
""")
code("""
import sys, warnings
sys.path.insert(0, '../src')
warnings.filterwarnings('ignore')
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from collections import Counter
from cargador import cargar_corpus, ETIQUETAS
pd.set_option('display.width', 160); pd.set_option('display.max_colwidth', 90)

df = cargar_corpus()
df['n_car'] = df.texto.str.len()
df['n_pal'] = df.texto.str.split().str.len()
df['n_etiq'] = df[ETIQUETAS].sum(axis=1)
df['pos'] = np.where(df.orden == 0, 'titular', np.where(df.orden == df.n_parrafos_doc - 1, 'ultimo', 'cuerpo'))
print(df.shape)
df.groupby(['fuente', 'estado']).size().unstack(fill_value=0)
""")
md("""
## 1. Tamaño y estados de anotación

Mantenemos separados tres estados: `etiquetado` (al menos una de las 14 etiquetas), `vacio` (lista vacía en el archivo oficial) y `no_framing` (etiqueta explícita `No framing`, que no pertenece a `labels.txt`). Todavía no sabemos si `vacio` significa «sin encuadre» o «sin anotar».
""")
code("""
res = df.groupby('fuente').agg(noticias=('doc_id', 'nunique'), parrafos=('doc_id', 'size'))
res['parrafos_por_noticia_mediana'] = df.groupby(['fuente', 'doc_id']).size().groupby('fuente').median()
res
""")
md("""
## 2. Longitud de los párrafos

Comparamos la longitud en palabras por estado y fuente.
""")
code("""
print(df.groupby(['fuente', 'estado']).n_pal.describe().round(1))
fig, ax = plt.subplots(figsize=(8, 4))
for (f, e), g in df.groupby(['fuente', 'estado']):
    if len(g) > 20:
        ax.hist(g.n_pal.clip(upper=200), bins=30, alpha=.5, density=True, label=f'{f} · {e} (n={len(g)})')
ax.set_xlabel('palabras por párrafo (recortado a 200)'); ax.set_ylabel('densidad')
ax.set_title('Longitud de los párrafos por fuente y estado'); ax.legend(); plt.tight_layout(); plt.show()
""")
md("## 3. Dónde aparecen los párrafos sin etiquetas")
code("""
t = pd.crosstab([df.fuente, df.pos], df.estado)
t['%vacio'] = (100 * t.get('vacio', 0) / t.sum(axis=1)).round(1)
print(t)
v = df[df.fuente == 'oct_EN'].groupby('doc_id').estado.apply(lambda s: (s == 'vacio').mean())
print('\\nProporción de vacíos por noticia en oct_EN:'); print(v.describe().round(2))
print('Noticias de oct_EN sin ningún vacío:', int((v == 0).sum()), 'de', len(v))
""")
md("""
## 4. Distribución de etiquetas y cardinalidad

Contamos solo párrafos `etiquetado`: los 6 `No framing` y los vacíos no suman a ninguna de las 14 columnas.
""")
code("""
et = df[df.estado == 'etiquetado']
frec = et.groupby('fuente')[ETIQUETAS].sum().T
frec['total'] = frec.sum(axis=1)
frec['%_parrafos_etiquetados'] = (100 * frec.total / len(et)).round(1)
print(frec.sort_values('total', ascending=False))
print('\\nEtiquetas por párrafo (solo etiquetados):')
print(pd.crosstab(et.fuente, et.n_etiq))
ax = frec.sort_values('total')[['oct_EN', 'trainB_EN']].plot.barh(stacked=True, figsize=(8, 5))
ax.set_xlabel('párrafos'); ax.set_title('Frecuencia de cada encuadre (párrafos etiquetados)')
plt.tight_layout(); plt.show()
""")
md("## 5. Coocurrencia de etiquetas")
code("""
E = et[ETIQUETAS].values
C = E.T @ E
cor = pd.DataFrame(C, index=ETIQUETAS, columns=ETIQUETAS)
prop = cor.div(np.diag(C), axis=0)   # de los párrafos con la etiqueta de la fila, proporción que tiene también la de la columna
fig, ax = plt.subplots(figsize=(9, 7))
im = ax.imshow(prop.values, cmap='Blues', vmin=0, vmax=0.5)
ax.set_xticks(range(14)); ax.set_xticklabels([e[:18] for e in ETIQUETAS], rotation=90)
ax.set_yticks(range(14)); ax.set_yticklabels([e[:18] for e in ETIQUETAS])
ax.set_title('P(columna | fila): coocurrencia entre encuadres'); plt.colorbar(im); plt.tight_layout(); plt.show()
pares = sorted([(ETIQUETAS[i], ETIQUETAS[j], int(C[i, j])) for i in range(14) for j in range(i + 1, 14)], key=lambda x: -x[2])
pd.DataFrame(pares[:8], columns=['etiqueta A', 'etiqueta B', 'párrafos juntos'])
""")
md("""
## 6. Párrafos repetidos entre noticias

Buscamos párrafos idénticos (normalizando espacios solo para esta comparación) y comparamos las etiquetas que recibieron.
""")
code("""
df['clave'] = df.texto.map(lambda s: ' '.join(s.split()))
rep = df.groupby('clave').filter(lambda x: len(x) > 1)
print('Grupos de párrafos repetidos:', rep.clave.nunique(), '| párrafos involucrados:', len(rep))
print('Documentos distintos por grupo:', rep.groupby('clave').doc_id.nunique().value_counts().to_dict())
pares_doc = Counter()
for k, x in rep.groupby('clave'):
    d = sorted(set(x.doc_id))
    for i in range(len(d)):
        for j in range(i + 1, len(d)):
            pares_doc[(d[i], d[j])] += 1
print('\\nPares de noticias y nº de párrafos compartidos:'); print(pares_doc.most_common())
res = []
for k, x in rep.groupby('clave'):
    s = {tuple(sorted(e)) for e in x.etiquetas}
    vac_vs_et = any(len(e) == 0 for e in x.etiquetas) and any(len(e) > 0 for e in x.etiquetas)
    res.append('idénticas' if len(s) == 1 else ('vacío vs etiquetado' if vac_vs_et else 'distintas'))
print('\\nAcuerdo de etiquetas en los grupos repetidos:', Counter(res))
ej = rep[rep.doc_id.isin(['EN_M_TRAIN_11.txt', 'EN_M_TRAIN_4.txt'])].sort_values(['clave', 'doc_id'])
ej[['doc_id', 'etiquetas', 'texto']].head(6)
""")
md("""
## 7. Alineación entre offsets y texto oficial

Revisamos cuántos párrafos tienen `raw[inicio:fin]` igual al texto del archivo `with-paragraphs`.
""")
code("""
print(pd.crosstab(df.fuente, df.alineacion))
des = df[df.alineacion.isin(['desplazada', 'otra'])]
des[['fuente', 'doc_id', 'inicio', 'fin', 'alineacion']]
""")
md("## 8. Ejemplos de párrafos vacíos y con `No framing`")
code("""
print('--- vacíos en cuerpo (muestra, semilla 2718) ---')
x = df[(df.estado == 'vacio') & (df.pos == 'cuerpo')].sample(4, random_state=2718)
for _, r in x.iterrows(): print(f'[{r.doc_id} {r.inicio}-{r.fin}]', r.texto[:230].replace('\\n', ' '), '\\n')
print('--- No framing ---')
for _, r in df[df.estado == 'no_framing'].iterrows(): print(f'[{r.doc_id} {r.inicio}-{r.fin}]', r.texto[:230].replace('\\n', ' '), '\\n')
""")

md("""
## 9. Qué observamos y qué implica

Cada punto se apoya en la salida de la sección indicada.

- **Tamaño (secciones 1 y 4).** 151 noticias y 1301 párrafos: 97 noticias y 1049 párrafos en `oct_EN` (mediana de 8 párrafos por noticia) y 54 noticias y 252 párrafos en `trainB_EN` (mediana de 4). Los párrafos de `oct_EN` son algo más largos (mediana de 52 palabras en etiquetados) que los de `trainB_EN` (41).
- **Desbalance (sección 4).** Entre los 1041 párrafos con etiquetas oficiales, `Security_and_defense` (21.5 %) y `Political` (20.6 %) son las más frecuentes y `Cultural_identity` (4.6 %) la menos frecuente, con 48 párrafos. Con tan pocos ejemplos, los resultados por etiqueta serán inestables.
- **Párrafos vacíos (secciones 2, 3 y 8).** Solo aparecen en `oct_EN`: 254 de 1049 (24 %). Se concentran en el titular (52.6 % de los titulares) pero también son 20.7 % de los párrafos de cuerpo, y 87 de las 97 noticias tienen al menos uno. Su longitud (mediana de 42 palabras) es parecida a la de los etiquetados (52), por lo que no se explican por ser párrafos triviales. En la muestra de la sección 8 hay cuerpos con contenido sustantivo, por ejemplo una cita de la relatora de la ONU sobre Cisjordania, así que **no podemos asumir que vacío signifique «sin encuadre»**.
- **Párrafos repetidos entre noticias (sección 6).** Hay 14 textos de párrafo que aparecen en dos noticias distintas, concentrados en cuatro pares de noticias (`EN_M_TRAIN_11`/`4`: 7 párrafos; `37`/`72`: 5; `13`/`21`: 1; `25`/`64`: 1). Sus etiquetas coinciden solo en 4 de los 14 casos; en 8 una copia está vacía y la otra tiene etiquetas. Esto muestra ruido de anotación en `oct_EN` y significa que dos noticias distintas pueden compartir texto.
- **Alineación (sección 7).** 11 párrafos tienen offsets desplazados respecto al texto oficial (3 en `EN_M_TRAIN_19`, 1 «otra» en `EN_TRAIL_1`, 8 en `trainB_EN` entre ellos 6 en `EN_TEST_doc_4`). El resto coincide exactamente o salvo espacios.

### Lo que esto sugiere (propuesta, pendiente de aprobación del equipo)

1. En la validación por noticia, mantener juntas en el mismo pliegue las noticias que comparten párrafos (los cuatro pares de la sección 6) para evitar fuga.
2. No mezclar sin más `vacio` con `sin encuadre` hasta tener respuesta de los organizadores. Mientras tanto se pueden plantear dos configuraciones comparables: entrenar y evaluar solo con párrafos etiquetados, y otra que trate `vacio` como `None` como lo hace el scorer. Se reportarían por separado.
3. Reportar resultados por fuente (`oct_EN` y `trainB_EN`), porque solo la primera tiene vacíos.
4. Conservar los 11 párrafos desplazados marcados, sin descartarlos.
""")

nb['cells'] = C
nbf.write(nb, 'notebooks/02_exploracion_corpus.ipynb')
