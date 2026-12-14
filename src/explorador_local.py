"""Genera un panel HTML LOCAL y autocontenido para explorar la interpretabilidad del proyecto.

NO se sube ni se comparte (contiene texto del corpus): es una herramienta de uso interno / demo en vivo.
Incluye: predictor interpretable que corre en el navegador (léxico + regresión logística exportados),
explorador de las 150 noticias párrafo por párrafo (gold vs modelo clásico vs mejor modelo, con los rasgos
del léxico y las palabras que disparan cada encuadre), atlas de los 14 encuadres, internos del modelo
(pesos, confusión, co-ocurrencia, comparación de métodos, F1 por etiqueta) y panorama de los datos.
Uso: python src/explorador_local.py   ->  explorador/encuadres.html
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ / "src"))
from cargador import ETIQUETAS, cargar_corpus  # noqa: E402
from lexico_encuadres import CaracterizadorLexico  # noqa: E402

SALIDA = RAIZ / "explorador" / "encuadres.html"
CORTO = {"Economic": "Economic", "Capacity_and_resources": "Capacity", "Morality": "Morality",
         "Fairness_and_equality": "Fairness", "Legality_Constitutionality_and_jurisprudence": "Legality",
         "Policy_prescription_and_evaluation": "Policy", "Crime_and_punishment": "Crime",
         "Security_and_defense": "Security", "Health_and_safety": "Health", "Quality_of_life": "Quality of life",
         "Cultural_identity": "Cultural identity", "Public_opinion": "Public opinion", "Political": "Political",
         "External_regulation_and_reputation": "External reg."}
CORTOS = [CORTO[e] for e in ETIQUETAS]
ENTIDADES = {"chernyshov", "nhs", "lazzarini", "unrwa", "israeli", "rwandan", "merkel", "cecot", "salvador",
             "britain", "european", "ice", "jenin", "pkk", "saf", "marines", "rsf", "nablus", "ajman", "mazou",
             "drc", "libya", "pope", "francis", "rumen", "radev", "ukrainians", "trump", "musk", "bannon", "maga",
             "carney", "modi", "iran", "erdogan", "turkey", "syria", "park", "docket", "chat", "fusionism", "thugs",
             "suspect", "library", "tank", "visitors", "edge", "instance", "ends", "taken", "issued", "rules",
             "separate", "neighbouring", "abroad", "designed", "extending", "control", "code", "value", "right",
             "private", "world", "access", "persons", "rebels", "settlers", "minerals", "rare", "advocates",
             "governorate", "bank", "hormuz", "india", "russia", "moscow", "january", "called", "human"}


def _pred(df_oof, idx_key):
    cols = ["pred_" + e for e in ETIQUETAS]
    return df_oof.set_index(idx_key)[cols]


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    d = cargar_corpus().reset_index(drop=True)
    d["key"] = d.doc_id + "|" + d.inicio.astype(str) + "|" + d.fin.astype(str)
    G = d[ETIQUETAS].values.astype(int)

    # --- Modelo interpretable para el navegador: léxico + regresión logística (datos etiquetados) ---
    etq = d[d.estado == "etiquetado"].reset_index(drop=True)
    lex = CaracterizadorLexico().ajustar(etq.texto.tolist(), etq[ETIQUETAS].values)
    Xtr = lex.transformar(etq.texto.tolist())
    Ytr = etq[ETIQUETAS].values
    W, B = np.zeros((14, 14)), np.zeros(14)
    for j in range(14):
        m = LogisticRegression(C=1.0, class_weight="balanced", max_iter=2000).fit(Xtr, Ytr[:, j])
        W[j] = m.coef_[0]; B[j] = m.intercept_[0]
    vocab = list(lex.vec.get_feature_names_out())
    vocabZ = {w: [round(float(z), 3) for z in lex.Z[i]] for i, w in enumerate(vocab)}

    # --- Predicciones OOF honestas: clásico (TF-IDF) y mejor (e5 inglés+todo) ---
    clas = _pred(pd.read_csv(RAIZ / "resultados" / "tfidf" / "A_todo_con_None_predicciones_OOF.csv").assign(
        key=lambda x: x.doc_id + "|" + x.inicio.astype(str) + "|" + x.fin.astype(str)), "key")
    best = _pred(pd.read_csv(RAIZ / "resultados" / "multilingue" / "A_todo_con_None_en_todo_e5-base_w1.0_OOF.csv").assign(
        key=lambda x: x.doc_id + "|" + x.inicio.astype(str) + "|" + x.fin.astype(str)), "key")
    Pc = clas.reindex(d.key).values
    Pb = best.reindex(d.key).values

    # --- Párrafos agrupados por noticia ---
    noticias = {}
    for i, r in d.iterrows():
        g = [j for j in range(14) if G[i, j]]
        c = [j for j in range(14) if Pc[i, j] == 1]
        b = [j for j in range(14) if Pb[i, j] == 1]
        noticias.setdefault(r.doc_id, []).append(
            {"o": int(r.orden), "t": int(r.orden == 0), "x": r.texto, "g": g, "c": c, "b": b})
    for k in noticias:
        noticias[k].sort(key=lambda p: p["o"])
    orden_not = sorted(noticias, key=lambda k: (d[d.doc_id == k].fuente.iloc[0], k))
    lista_not = [{"id": k, "n": len(noticias[k]), "p": noticias[k]} for k in orden_not]

    # --- Matrices: confusión y co-ocurrencia (sobre TF-IDF OOF) ---
    Gf = G.astype(float); Pcf = np.nan_to_num(Pc).astype(float); sop = Gf.sum(0)
    S = np.zeros((14, 14)); O = np.zeros((14, 14))
    for a in range(14):
        S[a] = (Gf[:, a] @ Pcf) / sop[a]
        O[a] = (Gf[:, a] @ Gf) / sop[a]

    # --- F1 por etiqueta (clásico vs mejor) ---
    f1c = [round(f1_score(G[:, j], np.nan_to_num(Pc)[:, j], zero_division=0), 3) for j in range(14)]
    f1b = [round(f1_score(G[:, j], np.nan_to_num(Pb)[:, j], zero_division=0), 3) for j in range(14)]

    # --- Palabras top por encuadre (reales, sin filtrar: incluye nombres propios) ---
    topwords = {}
    Zdf = pd.DataFrame(lex.Z, index=vocab, columns=ETIQUETAS)
    for j, e in enumerate(ETIQUETAS):
        s = Zdf[e].sort_values(ascending=False).head(10)
        topwords[j] = [[w, round(float(v), 2)] for w, v in s.items()]

    # --- Distribuciones ---
    freq = [int(G[:, j].sum()) for j in range(14)]
    npl = G.sum(1)
    hist = [int((npl == k).sum()) for k in range(0, 6)]
    hist[5] = int((npl >= 5).sum())
    idiomas = [["Italiano", 1328], ["Portugués", 1298], ["Inglés", 1288], ["Polaco", 1263], ["Alemán", 1119],
               ["Búlgaro", 881], ["Francés", 737], ["Ruso", 676], ["Griego", 368], ["Georgiano", 72], ["Español", 61]]

    data = {
        "frames": [{"full": e, "short": CORTO[e]} for e in ETIQUETAS],
        "model": {"W": [[round(x, 3) for x in row] for row in W.tolist()],
                  "B": [round(x, 3) for x in B.tolist()], "umbral": 0.4, "vocabZ": vocabZ},
        "noticias": lista_not,
        "conf": [[round(x, 3) for x in row] for row in S.tolist()],
        "coo": [[round(x, 3) for x in row] for row in O.tolist()],
        "lrW": [[round(x, 3) for x in row] for row in W.tolist()],
        "f1c": f1c, "f1b": f1b, "freq": freq, "hist": hist, "idiomas": idiomas,
        "topwords": topwords,
        "metodos": [["TF-IDF", 0.295, 0.246], ["Léxico (14)", 0.272, 0.251], ["Emb. bge+mpnet", 0.345, 0.347],
                    ["e5 solo inglés", 0.350, 0.354], ["e5 inglés+todo", 0.384, 0.391]],
        "problemas": [
            ["Clase None ambigua", "Confirmado con organizadores: lista vacía = None. Evaluamos con la config. A."],
            ["Noticias duplicadas (3 pares)", "Validación por noticia: la noticia entera cae en un solo pliegue."],
            ["Etiquetas desbalanceadas (219 vs 48)", "Reportamos macro-F1 y no descartamos las etiquetas raras."],
            ["Los datos cambiaron a mitad", "Recalculamos todo sobre la versión revisada, con partición fija nueva."],
            ["Offsets ≠ texto normalizado (12)", "Usamos el texto por offsets sin normalizar (confirmado)."]],
        "stats": {"parrafos": int(len(d)), "noticias": int(d.doc_id.nunique()), "none": int((npl == 0).sum()),
                  "multi": int((npl >= 2).sum())},
    }

    SALIDA.parent.mkdir(parents=True, exist_ok=True)
    html = PLANTILLA.replace("/*DATA*/", json.dumps(data, ensure_ascii=False))
    SALIDA.write_text(html, encoding="utf-8")
    kb = SALIDA.stat().st_size / 1024
    print(f"Escrito: {SALIDA}  ({kb:.0f} KB)")
    print(f"Noticias: {len(lista_not)} | párrafos: {len(d)} | vocab léxico: {len(vocab)}")


PLANTILLA = r"""<!doctype html>
<html lang="es">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Explorador de Encuadres</title>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=Space+Grotesk:wght@500;600;700&display=swap">
<style>
/* Panel de interpretabilidad — paleta petróleo/naranja del proyecto; claro+oscuro por tokens */
:root{
  --petroleo:#23575A; --naranja:#E1812C; --tinta:#222222; --gris:#F3F1EC;
  --bg:#F3F1EC; --surf:#ffffff; --surf2:#efece4; --fg:#222222; --muted:#6b6b66;
  --line:#e2ddd2; --accent:#E1812C; --brand:#23575A; --brand-soft:#23575a1a;
  --good:#3f7d54; --bad:#c05a3a; --shadow:0 1px 2px #0000000d,0 8px 24px #23575a12;
  --disp:'Space Grotesk',ui-sans-serif,system-ui,sans-serif;
  --body:'Inter',ui-sans-serif,system-ui,-apple-system,sans-serif;
}
@media (prefers-color-scheme:dark){:root:not([data-theme="light"]){
  --bg:#13201f; --surf:#1b2b2a; --surf2:#172322; --fg:#eceae4; --muted:#9aa7a2;
  --line:#2a3b39; --brand:#5fb0a6; --brand-soft:#5fb0a61f; --accent:#E8924a;
  --good:#6fcf97; --bad:#e8865f; --shadow:0 1px 2px #00000030,0 10px 30px #0000003a; color-scheme:dark;}}
:root[data-theme="dark"]{
  --bg:#13201f; --surf:#1b2b2a; --surf2:#172322; --fg:#eceae4; --muted:#9aa7a2;
  --line:#2a3b39; --brand:#5fb0a6; --brand-soft:#5fb0a61f; --accent:#E8924a;
  --good:#6fcf97; --bad:#e8865f; --shadow:0 1px 2px #00000030,0 10px 30px #0000003a; color-scheme:dark;}
*{box-sizing:border-box}
html,body{margin:0}
body{background:var(--bg);color:var(--fg);font-family:var(--body);font-size:15px;line-height:1.55;
  -webkit-font-smoothing:antialiased}
h1,h2,h3{font-family:var(--disp);font-weight:600;line-height:1.15;text-wrap:balance;margin:0}
a{color:var(--brand)}
.wrap{max-width:1180px;margin:0 auto;padding-left:max(16px,env(safe-area-inset-left,0));padding-right:max(16px,env(safe-area-inset-right,0))}
.mono{font-variant-numeric:tabular-nums}
/* Encabezado */
header.top{position:sticky;top:0;z-index:30;background:color-mix(in srgb,var(--bg) 88%,transparent);
  backdrop-filter:blur(8px);border-bottom:1px solid var(--line)}
.topbar{display:flex;align-items:center;gap:14px;padding-block:12px;flex-wrap:wrap}
.brandmark{width:30px;height:30px;border-radius:8px;background:
  linear-gradient(135deg,var(--brand),var(--accent));flex:none}
.title-h{font-size:19px;letter-spacing:-.01em}
.sub{color:var(--muted);font-size:12.5px}
nav.tabs{display:flex;gap:4px;margin-left:auto;flex-wrap:wrap}
nav.tabs button{font-family:var(--disp);font-weight:500;font-size:13.5px;color:var(--muted);background:none;
  border:0;padding:8px 12px;border-radius:9px;cursor:pointer;transition:.15s}
nav.tabs button:hover{color:var(--fg);background:var(--surf2)}
nav.tabs button.on{color:var(--fg);background:var(--brand-soft);box-shadow:inset 0 0 0 1px var(--line)}
.theme-btn{border:1px solid var(--line);background:var(--surf);color:var(--fg);border-radius:9px;
  width:34px;height:34px;cursor:pointer;font-size:15px}
/* Hero stats */
.hero{padding-block:22px 10px}
.hero h1{font-size:clamp(26px,4vw,38px);letter-spacing:-.02em}
.hero p.lead{color:var(--muted);max-width:60ch;margin:8px 0 0}
.tiles{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:12px;margin-top:18px}
.tile{background:var(--surf);border:1px solid var(--line);border-radius:14px;padding:14px 16px;box-shadow:var(--shadow)}
.tile .n{font-family:var(--disp);font-weight:700;font-size:26px;letter-spacing:-.02em}
.tile .l{color:var(--muted);font-size:12.5px;margin-top:2px}
.tile .n.accent{color:var(--accent)} .tile .n.brand{color:var(--brand)}
/* Secciones */
section.view{display:none;padding-block:20px 60px}
section.view.on{display:block}
.card{background:var(--surf);border:1px solid var(--line);border-radius:16px;padding:18px;box-shadow:var(--shadow)}
.grid2{display:grid;grid-template-columns:1fr 1fr;gap:16px}
.grid-side{display:grid;grid-template-columns:300px 1fr;gap:16px}
@media(max-width:820px){.grid2,.grid-side{grid-template-columns:1fr}}
h2.vh{font-size:21px;letter-spacing:-.01em;margin-bottom:4px}
.vh-sub{color:var(--muted);font-size:13.5px;margin-bottom:14px;max-width:70ch}
.eyebrow{font-family:var(--disp);text-transform:uppercase;letter-spacing:.08em;font-size:11px;color:var(--accent);
  font-weight:600;margin-bottom:6px}
/* Badges de encuadre */
.badge{display:inline-flex;align-items:center;gap:5px;font-size:12px;font-weight:600;padding:3px 9px;
  border-radius:999px;white-space:nowrap;margin:2px 3px 2px 0;font-variant-numeric:tabular-nums}
.badge.gold{background:var(--brand-soft);color:var(--brand);box-shadow:inset 0 0 0 1px color-mix(in srgb,var(--brand) 35%,transparent)}
.badge.pred{background:transparent;color:var(--accent);box-shadow:inset 0 0 0 1px color-mix(in srgb,var(--accent) 45%,transparent)}
.badge.hit{background:color-mix(in srgb,var(--good) 16%,transparent);color:var(--good);box-shadow:inset 0 0 0 1px color-mix(in srgb,var(--good) 40%,transparent)}
.badge.miss{background:color-mix(in srgb,var(--bad) 14%,transparent);color:var(--bad);box-shadow:inset 0 0 0 1px color-mix(in srgb,var(--bad) 40%,transparent)}
.badge.none{background:var(--surf2);color:var(--muted);box-shadow:inset 0 0 0 1px var(--line)}
/* Predictor */
.pred-grid{display:grid;grid-template-columns:1fr 1fr;gap:16px}
@media(max-width:820px){.pred-grid{grid-template-columns:1fr}}
textarea{width:100%;min-height:140px;resize:vertical;font-family:var(--body);font-size:14.5px;color:var(--fg);
  background:var(--surf2);border:1px solid var(--line);border-radius:12px;padding:12px;line-height:1.5}
textarea:focus{outline:2px solid var(--accent);outline-offset:1px}
.btn{font-family:var(--disp);font-weight:600;font-size:14px;color:#fff;background:var(--brand);border:0;
  padding:10px 16px;border-radius:11px;cursor:pointer}
.btn:hover{filter:brightness(1.07)} .btn.sec{background:var(--surf2);color:var(--fg);border:1px solid var(--line)}
.chips{display:flex;gap:6px;flex-wrap:wrap;margin-top:10px}
.chip{font-size:12px;color:var(--muted);background:var(--surf2);border:1px solid var(--line);border-radius:999px;
  padding:4px 10px;cursor:pointer}
.chip:hover{color:var(--fg);border-color:var(--accent)}
/* Barras de rasgos / probabilidades */
.bars{display:flex;flex-direction:column;gap:5px}
.bar-row{display:grid;grid-template-columns:96px 1fr 42px;align-items:center;gap:8px;font-size:12.5px}
.bar-row .lab{color:var(--muted);text-align:right;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.bar-track{height:14px;background:var(--surf2);border-radius:4px;position:relative;overflow:hidden}
.bar-fill{height:100%;border-radius:4px;background:var(--brand)}
.bar-fill.acc{background:var(--accent)}
.bar-row .val{color:var(--fg);font-variant-numeric:tabular-nums;text-align:right}
.bar-row.top .lab{color:var(--fg);font-weight:600}
/* Diverging feature bars */
.dv{display:flex;flex-direction:column;gap:4px}
.dv-row{display:grid;grid-template-columns:96px 1fr 38px;align-items:center;gap:8px;font-size:12px}
.dv-row .lab{color:var(--muted);text-align:right;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.dv-track{position:relative;height:13px;background:var(--surf2);border-radius:3px}
.dv-mid{position:absolute;left:50%;top:0;bottom:0;width:1px;background:var(--line)}
.dv-fill{position:absolute;top:0;bottom:0;border-radius:3px}
.dv-fill.pos{background:var(--brand)} .dv-fill.neg{background:color-mix(in srgb,var(--accent) 70%,#999)}
.dv-row.hot .lab{color:var(--accent);font-weight:700}
/* Texto con palabras resaltadas */
.ptext{font-size:14.5px;line-height:1.7}
.ptext .hl{background:color-mix(in srgb,var(--accent) 22%,transparent);border-radius:4px;padding:0 2px;
  box-shadow:inset 0 -2px 0 color-mix(in srgb,var(--accent) 55%,transparent);cursor:help}
.ptext.title{font-family:var(--disp);font-weight:600;font-size:16px}
/* Explorador: sidebar noticias */
.news-list{max-height:72vh;overflow:auto;border:1px solid var(--line);border-radius:12px;background:var(--surf)}
.news-item{padding:9px 12px;border-bottom:1px solid var(--line);cursor:pointer;font-size:13px}
.news-item:hover{background:var(--surf2)} .news-item.on{background:var(--brand-soft)}
.news-item .id{font-weight:600;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
.news-item .m{color:var(--muted);font-size:11.5px}
.search{width:100%;padding:9px 12px;border:1px solid var(--line);border-radius:12px 12px 0 0;background:var(--surf2);
  color:var(--fg);font-family:var(--body);font-size:13px;border-bottom:0}
.filters{display:flex;gap:6px;flex-wrap:wrap;margin-bottom:12px}
.pcard{border:1px solid var(--line);border-radius:14px;padding:14px 16px;margin-bottom:12px;background:var(--surf)}
.pcard.err{box-shadow:inset 3px 0 0 var(--bad)}
.prow{display:grid;grid-template-columns:1fr;gap:10px}
.plabels{display:flex;flex-wrap:wrap;gap:12px;margin-top:8px;font-size:12px}
.plabels .grp .k{color:var(--muted);text-transform:uppercase;letter-spacing:.06em;font-size:10.5px;font-weight:600;margin-right:4px}
.tag-title{font-size:10.5px;font-weight:600;color:var(--accent);text-transform:uppercase;letter-spacing:.06em;margin-bottom:4px}
/* Heatmap (una sola rejilla: etiquetas y celdas alineadas) */
.heatbox{overflow-x:auto;max-width:100%}
.heatg{display:grid;grid-template-columns:72px repeat(14,minmax(15px,1fr));gap:2px;min-width:380px;align-items:stretch}
.heatg .cell{aspect-ratio:1;border-radius:3px;cursor:help;min-width:0}
.heatg .cell.diag{box-shadow:inset 0 0 0 1.5px var(--fg)}
.heatg .ylab{font-size:9.5px;color:var(--muted);display:flex;align-items:center;justify-content:flex-end;
  text-align:right;padding-right:5px;white-space:nowrap;overflow:hidden}
.heatg .xlab{writing-mode:vertical-rl;transform:rotate(180deg);font-size:9px;color:var(--muted);
  justify-self:center;align-self:end;white-space:nowrap;overflow:hidden;max-height:74px}
/* Atlas encuadres */
.atlas{display:grid;grid-template-columns:repeat(auto-fill,minmax(250px,1fr));gap:14px}
.fcard{border:1px solid var(--line);border-radius:14px;padding:14px;background:var(--surf)}
.fcard h3{font-size:15px}
.fcard .meta{display:flex;gap:14px;color:var(--muted);font-size:12px;margin:6px 0 10px}
.fcard .meta b{color:var(--fg)}
.wordrow{display:flex;flex-wrap:wrap;gap:5px}
.word{font-size:12px;background:var(--surf2);border:1px solid var(--line);border-radius:7px;padding:2px 8px}
.word b{color:var(--brand)}
/* tooltip */
.tt{position:fixed;z-index:60;pointer-events:none;background:var(--tinta);color:#fff;font-size:11.5px;
  padding:6px 9px;border-radius:7px;box-shadow:0 6px 20px #0006;max-width:240px;opacity:0;transition:opacity .1s}
:root[data-theme="dark"] .tt,:root:not([data-theme="light"]) .tt{background:#0c1413;box-shadow:0 6px 20px #000a}
.legend{display:flex;gap:14px;flex-wrap:wrap;font-size:12px;color:var(--muted);margin-top:8px}
.legend i{display:inline-block;width:11px;height:11px;border-radius:3px;margin-right:5px;vertical-align:-1px}
.note{font-size:12px;color:var(--muted);margin-top:10px;line-height:1.5}
.sec-head{margin:26px 0 12px}
footer{border-top:1px solid var(--line);color:var(--muted);font-size:12px;padding:20px 0 40px;text-align:center}
</style>
</head>
<body>
<div id="tt" class="tt"></div>
<header class="top"><div class="wrap topbar">
  <div class="brandmark"></div>
  <div><div class="title-h">Explorador de Encuadres</div>
  <div class="sub">SemEval-2027 Task 9 · equipo SinGPU · herramienta local</div></div>
  <nav class="tabs" id="tabs">
    <button data-v="pred" class="on">Predictor</button>
    <button data-v="news">Noticias</button>
    <button data-v="frames">Encuadres</button>
    <button data-v="model">El modelo</button>
    <button data-v="data">Los datos</button>
  </nav>
  <button class="theme-btn" id="theme" title="Tema">◐</button>
</div></header>

<main class="wrap">

<!-- ===================== PREDICTOR ===================== -->
<section class="view on" id="v-pred">
  <div class="hero">
    <div class="eyebrow">Caja de cristal en vivo</div>
    <h1>Pega un párrafo en inglés y mira <em>por qué</em> el modelo decide</h1>
    <p class="lead">El modelo interpretable (léxico de 14 rasgos + regresión logística) corre aquí mismo, en tu
    navegador. No hay caja negra: ves qué rasgos se encienden y qué palabras los disparan.</p>
    <div class="tiles" id="tiles"></div>
  </div>
  <div class="pred-grid" style="margin-top:8px">
    <div class="card">
      <div class="eyebrow">Entrada</div>
      <textarea id="inp" placeholder="e.g. A court ruled the detention law unconstitutional after prosecutors filed charges."></textarea>
      <div style="display:flex;gap:8px;margin-top:10px"><button class="btn" id="go">Analizar</button>
      <button class="btn sec" id="clr">Limpiar</button></div>
      <div class="chips" id="examples"></div>
    </div>
    <div class="card">
      <div class="eyebrow">Encuadres detectados</div>
      <div id="pred-out" class="bars"></div>
      <div class="eyebrow" style="margin-top:16px">Texto, con las palabras que pesan</div>
      <div id="pred-text" class="ptext"></div>
    </div>
  </div>
  <div class="card" style="margin-top:16px">
    <div class="eyebrow">Los 14 rasgos del léxico de este texto</div>
    <div class="vh-sub">Cada rasgo es qué tan cargado está el texto del vocabulario de ese encuadre (media del z de sus palabras).</div>
    <div id="pred-feats" class="dv"></div>
  </div>
</section>

<!-- ===================== NOTICIAS ===================== -->
<section class="view" id="v-news">
  <h2 class="vh">Explora cada noticia, párrafo por párrafo</h2>
  <p class="vh-sub">Para cada párrafo: la verdad (gold), lo que predice el modelo clásico (TF-IDF, fuera de pliegue)
  y el mejor modelo (e5 multilingüe, fuera de pliegue), con sus rasgos del léxico y las palabras que disparan cada encuadre.
  El primer párrafo de cada noticia es su titular.</p>
  <div class="grid-side">
    <div>
      <input class="search" id="nsearch" placeholder="Buscar noticia…">
      <div class="news-list" id="news-list"></div>
    </div>
    <div>
      <div class="filters" id="nfilters">
        <button class="chip" data-f="all" style="border-color:var(--accent)">Todas</button>
        <button class="chip" data-f="err">Solo errores del clásico</button>
        <button class="chip" data-f="none">Solo None</button>
        <button class="chip" data-f="multi">Multietiqueta</button>
      </div>
      <div id="news-body"></div>
    </div>
  </div>
</section>

<!-- ===================== ENCUADRES ===================== -->
<section class="view" id="v-frames">
  <h2 class="vh">Atlas de los 14 encuadres</h2>
  <p class="vh-sub">Cada encuadre con su vocabulario característico <b>real</b> (log-momios, tal cual lo usa el modelo),
  su frecuencia en el corpus y el F1 que alcanza el modelo clásico y el mejor. Verás que varios ``top'' son
  <b>nombres propios o lugares</b> (Israel, Jenin, Trump): con corpus chico, parte de la señal de encuadre es en
  realidad señal de <b>tema</b>, y el modelo lo aprovecha.</p>
  <div class="atlas" id="atlas"></div>
</section>

<!-- ===================== MODELO ===================== -->
<section class="view" id="v-model">
  <h2 class="vh">Cómo decide el modelo</h2>
  <p class="vh-sub">De lo interpretable a lo opaco: los pesos que aprendió, qué confunde y cuánto rinde cada método.</p>
  <div class="grid2">
    <div class="card"><div class="eyebrow">El modelo se explica a sí mismo</div>
      <div class="vh-sub">Peso del rasgo (columna) hacia la etiqueta (fila) en la regresión. La diagonal domina: cada
      rasgo pesa sobre su propio encuadre.</div>
      <div id="hm-lr"></div></div>
    <div class="card"><div class="eyebrow">Confusión</div>
      <div class="vh-sub">Cuando el gold es la fila, con qué probabilidad el clásico predice la columna. Dos columnas
      dominan: Political y Security (sobrepredicción).</div>
      <div id="hm-conf"></div></div>
  </div>
  <div class="grid2" style="margin-top:16px">
    <div class="card"><div class="eyebrow">Comparación de métodos</div>
      <div class="vh-sub">micro-F1 (barra) y macro-F1 de 14 etiquetas (marca), config. A. Piso trivial 0.17.</div>
      <div id="bars-met"></div></div>
    <div class="card"><div class="eyebrow">F1 por encuadre</div>
      <div class="vh-sub">Qué encuadres se aprenden y cuáles no, clásico vs mejor modelo.</div>
      <div id="bars-f1"></div></div>
  </div>
  <div class="card" style="margin-top:16px"><div class="eyebrow">Co-ocurrencia real de etiquetas</div>
    <div class="vh-sub">Cuando el gold es la fila, qué otra etiqueta trae de verdad. Explica por qué parte de la
    confusión no es error: esas etiquetas conviven.</div>
    <div id="hm-coo" style="max-width:560px"></div></div>
</section>

<!-- ===================== DATOS ===================== -->
<section class="view" id="v-data">
  <h2 class="vh">Los datos de un vistazo</h2>
  <p class="vh-sub">El corpus en inglés es pequeño y desbalanceado; los otros idiomas son el combustible de la
  transferencia translingüe.</p>
  <div class="grid2">
    <div class="card"><div class="eyebrow">Frecuencia de los 14 encuadres</div>
      <div class="vh-sub">De 219 (Security) a 48 (Cultural identity): muy desigual.</div>
      <div id="bars-freq"></div></div>
    <div class="card"><div class="eyebrow">Encuadres por párrafo</div>
      <div class="vh-sub">De cero (None) a varios: la tarea es multietiqueta.</div>
      <div id="bars-hist"></div></div>
  </div>
  <div class="grid2" style="margin-top:16px">
    <div class="card"><div class="eyebrow">Idiomas (párrafos)</div>
      <div class="vh-sub">El inglés se evalúa; los otros 10 solo entrenan (+7803 párrafos).</div>
      <div id="bars-lang"></div></div>
    <div class="card"><div class="eyebrow">Problemas en los datos y cómo los resolvimos</div>
      <div id="problems"></div></div>
  </div>
</section>

<footer class="wrap">Herramienta local de interpretabilidad · no distribuir (contiene texto del corpus) ·
 modelo interpretable: léxico de encuadres (log-momios, Monroe 2008) + regresión logística.</footer>
</main>

<script>
const D = /*DATA*/;
const FR = D.frames, SH = FR.map(f=>f.short);
const $=s=>document.querySelector(s), el=(t,c,h)=>{const e=document.createElement(t);if(c)e.className=c;if(h!=null)e.innerHTML=h;return e;};
const sig=x=>1/(1+Math.exp(-x)), mean=a=>a.length?a.reduce((s,v)=>s+v,0)/a.length:0, clamp=(x,a,b)=>Math.max(a,Math.min(b,x));

/* ---------- tema ---------- */
(function(){const t=$('#theme');function cur(){return document.documentElement.getAttribute('data-theme');}
 t.onclick=()=>{let n=cur();let dark=n?n==='dark':matchMedia('(prefers-color-scheme:dark)').matches;
   document.documentElement.setAttribute('data-theme',dark?'light':'dark');};})();

/* ---------- tabs ---------- */
$('#tabs').addEventListener('click',e=>{const b=e.target.closest('button');if(!b)return;
  document.querySelectorAll('#tabs button').forEach(x=>x.classList.toggle('on',x===b));
  const v=b.dataset.v;document.querySelectorAll('section.view').forEach(s=>s.classList.toggle('on',s.id==='v-'+v));
  window.scrollTo({top:0});if(v==='model')drawModel();if(v==='frames')drawAtlas();if(v==='data')drawData();});

/* ---------- tooltip ---------- */
const TT=$('#tt');
function tip(elm,html){elm.addEventListener('mousemove',e=>{TT.innerHTML=html;TT.style.opacity=1;
  TT.style.left=Math.min(e.clientX+12,innerWidth-250)+'px';TT.style.top=(e.clientY+14)+'px';});
  elm.addEventListener('mouseleave',()=>TT.style.opacity=0);}

/* ---------- motor del modelo interpretable (idéntico al de Python) ---------- */
function tokens(txt){const m=(txt.toLowerCase().match(/[a-z]{3,}/g)||[]);const s=new Set();
  m.forEach(w=>{if(D.model.vocabZ[w])s.add(w);});return [...s];}
function featuresOf(txt){const ws=tokens(txt);const f=new Array(14).fill(0);
  if(!ws.length)return {f,ws};for(let k=0;k<14;k++){let s=0;ws.forEach(w=>s+=D.model.vocabZ[w][k]);f[k]=s/ws.length;}
  return {f,ws};}
function predict(txt){const {f,ws}=featuresOf(txt);const prob=[];
  for(let j=0;j<14;j++){let z=D.model.B[j];for(let k=0;k<14;k++)z+=D.model.W[j][k]*f[k];prob.push(sig(z));}
  return {f,ws,prob};}
function drivers(ws,frame,top=4){return ws.map(w=>[w,D.model.vocabZ[w][frame]]).filter(a=>a[1]>0.4)
  .sort((a,b)=>b[1]-a[1]).slice(0,top).map(a=>a[0]);}

/* ---------- barras ---------- */
function barRow(lab,frac,val,cls,top){const r=el('div','bar-row'+(top?' top':''));
  r.appendChild(el('div','lab',lab));const t=el('div','bar-track');const f=el('div','bar-fill'+(cls?' '+cls:''));
  f.style.width=clamp(frac*100,1,100)+'%';t.appendChild(f);r.appendChild(t);r.appendChild(el('div','val',val));return r;}
function barList(parent,rows){parent.innerHTML='';rows.forEach(r=>parent.appendChild(barRow(...r)));}
/* diverging (z +/-) */
function dvList(parent,vals){parent.innerHTML='';const mx=Math.max(0.1,...vals.map(v=>Math.abs(v)));
  const ord=vals.map((v,i)=>[i,v]).sort((a,b)=>b[1]-a[1]);
  ord.forEach(([i,v],rank)=>{const row=el('div','dv-row'+(rank===0&&v>0?' hot':''));
    row.appendChild(el('div','lab',SH[i]));const t=el('div','dv-track');t.appendChild(el('div','dv-mid'));
    const f=el('div','dv-fill '+(v>=0?'pos':'neg'));const w=Math.abs(v)/mx*50;
    f.style.width=w+'%';f.style.left=(v>=0?50:50-w)+'%';t.appendChild(f);
    const val=el('div','val',v.toFixed(2));val.style.cssText='font-size:11px;color:var(--muted);width:34px;text-align:right';
    row.appendChild(t);row.appendChild(val);tip(row,SH[i]+': z = '+v.toFixed(2));parent.appendChild(row);});}

/* ---------- PREDICTOR ---------- */
function tiles(){const s=D.stats;const T=[['parrafos',s.parrafos,'párrafos en inglés','brand'],
  ['noticias',s.noticias,'noticias','brand'],['encuadres',14,'encuadres','accent'],
  ['micro',0.384,'micro-F1 (mejor modelo)','accent']];
  $('#tiles').innerHTML='';T.forEach(([k,n,l,c])=>{const t=el('div','tile');
    t.innerHTML='<div class="n '+c+'">'+(k==='micro'?n.toFixed(3):n)+'</div><div class="l">'+l+'</div>';
    $('#tiles').appendChild(t);});}
const EXAMPLES=["A court ruled the detention law unconstitutional after prosecutors filed charges.",
  "The strike will cost the local economy billions in lost trade and investment.",
  "Health officials warned the vaccine shortage could raise deaths among children.",
  "Police arrested dozens of protesters as tensions over the new policy escalated."];
function renderPredict(txt){const {f,ws,prob}=predict(txt);
  const ord=prob.map((p,i)=>[i,p]).sort((a,b)=>b[1]-a[1]);
  barList($('#pred-out'),ord.map(([i,p],r)=>{const on=p>=D.model.umbral;
    return [FR[i].short+(on?' ✓':''),p,(p*100|0)+'%',on?'acc':'',on];}));
  dvList($('#pred-feats'),f);
  /* texto resaltado: palabras que disparan los encuadres predichos */
  const hotFrames=ord.filter(([i,p])=>p>=D.model.umbral).map(a=>a[0]);
  const drv={};hotFrames.forEach(fr=>drivers(ws,fr).forEach(w=>{(drv[w]=drv[w]||[]).push(fr);}));
  const out=txt.replace(/([A-Za-z]{3,})/g,(m)=>{const lw=m.toLowerCase();
    if(drv[lw])return '<span class="hl" data-fr="'+drv[lw].map(x=>FR[x].short).join(', ')+'">'+m+'</span>';return m;});
  const pt=$('#pred-text');pt.innerHTML=out||'<span style="color:var(--muted)">—</span>';
  pt.querySelectorAll('.hl').forEach(s=>tip(s,'empuja a: '+s.dataset.fr));}
$('#go').onclick=()=>renderPredict($('#inp').value);
$('#clr').onclick=()=>{$('#inp').value='';renderPredict('');};
(function(){EXAMPLES.forEach(x=>{const c=el('div','chip',x.length>52?x.slice(0,50)+'…':x);
  c.onclick=()=>{$('#inp').value=x;renderPredict(x);};$('#examples').appendChild(c);});})();

/* ---------- NOTICIAS ---------- */
let curFilter='all', curNews=null;
function newsMatch(n){if(curFilter==='all')return true;
  return n.p.some(p=>{if(curFilter==='none')return p.g.length===0;
    if(curFilter==='multi')return p.g.length>=2;
    if(curFilter==='err')return JSON.stringify([...p.c].sort())!==JSON.stringify([...p.g].sort());});}
function renderNewsList(q){const L=$('#news-list');L.innerHTML='';
  D.noticias.filter(n=>newsMatch(n)&&(!q||n.id.toLowerCase().includes(q))).forEach(n=>{
    const it=el('div','news-item'+(curNews===n.id?' on':''));
    it.innerHTML='<div class="id">'+n.id.replace('.txt','')+'</div><div class="m">'+n.n+' párrafos</div>';
    it.onclick=()=>{curNews=n.id;renderNewsList(q);renderNews(n);};L.appendChild(it);});}
function labelsHtml(arr,cls){return arr.length?arr.map(i=>'<span class="badge '+cls+'">'+FR[i].short+'</span>').join('')
  :'<span class="badge none">—</span>';}
function hitHtml(gold,pred){/* pred con acierto/fallo respecto al gold */
  if(!pred.length)return '<span class="badge none">(nada)</span>';
  return pred.map(i=>'<span class="badge '+(gold.includes(i)?'hit':'miss')+'">'+FR[i].short+(gold.includes(i)?' ✓':' ✗')+'</span>').join('');}
function highlightText(p){const {ws}=featuresOf(p.x);const drv={};
  [...new Set([...p.g,...p.c])].forEach(fr=>drivers(ws,fr,3).forEach(w=>{(drv[w]=drv[w]||[]).push(fr);}));
  const out=p.x.replace(/([A-Za-z]{3,})/g,m=>{const lw=m.toLowerCase();
    if(drv[lw])return '<span class="hl" data-fr="'+drv[lw].map(x=>FR[x].short).join(', ')+'">'+m+'</span>';return m;});
  return out;}
function renderNews(n){const B=$('#news-body');B.innerHTML='';
  const head=el('div','');head.innerHTML='<h3 style="font-size:17px;margin-bottom:2px">'+n.id.replace('.txt','')+
    '</h3><div class="vh-sub">'+n.n+' párrafos · el primero es el titular</div>';B.appendChild(head);
  n.p.forEach(p=>{const err=JSON.stringify([...p.c].sort())!==JSON.stringify([...p.g].sort());
    const card=el('div','pcard'+(err?' err':''));
    if(p.t)card.appendChild(el('div','tag-title','Titular'));
    const tx=el('div','ptext'+(p.t?' title':''));tx.innerHTML=highlightText(p);card.appendChild(tx);
    tx.querySelectorAll('.hl').forEach(s=>tip(s,'vocabulario de: '+s.dataset.fr));
    const lab=el('div','plabels');
    lab.innerHTML='<div class="grp"><span class="k">Gold</span>'+labelsHtml(p.g,'gold')+'</div>'+
      '<div class="grp"><span class="k">Clásico</span>'+hitHtml(p.g,p.c)+'</div>'+
      '<div class="grp"><span class="k">Mejor (e5)</span>'+hitHtml(p.g,p.b)+'</div>';
    card.appendChild(lab);
    /* rasgos top del léxico de este párrafo */
    const {f}=featuresOf(p.x);const ord=f.map((v,i)=>[i,v]).sort((a,b)=>b[1]-a[1]).slice(0,5);
    const fb=el('div','bars');fb.style.marginTop='10px';
    ord.forEach(([i,v])=>{const mx=Math.max(0.1,...f.map(Math.abs));
      fb.appendChild(barRow(FR[i].short,Math.max(0,v)/mx,v.toFixed(2),'',false));});
    const fh=el('div','tag-title','Rasgos del léxico');fh.style.marginTop='10px';card.appendChild(fh);card.appendChild(fb);
    B.appendChild(card);});}
$('#nsearch').oninput=e=>renderNewsList(e.target.value.toLowerCase().trim());
$('#nfilters').addEventListener('click',e=>{const b=e.target.closest('button');if(!b)return;curFilter=b.dataset.f;
  document.querySelectorAll('#nfilters .chip').forEach(c=>c.style.borderColor=c===b?'var(--accent)':'var(--line)');
  renderNewsList($('#nsearch').value.toLowerCase().trim());});

/* ---------- ATLAS ---------- */
let atlasDone=false;
function drawAtlas(){if(atlasDone)return;atlasDone=true;const A=$('#atlas');
  FR.forEach((fr,j)=>{const c=el('div','fcard');
    const words=D.topwords[j].slice(0,8).map(([w,z])=>'<span class="word">'+w+' <b>'+z.toFixed(1)+'</b></span>').join('');
    c.innerHTML='<h3>'+fr.short+'</h3><div class="meta"><span><b>'+D.freq[j]+'</b> párrafos</span>'+
      '<span>F1 clásico <b>'+D.f1c[j].toFixed(2)+'</b></span><span>F1 mejor <b>'+D.f1b[j].toFixed(2)+'</b></span></div>'+
      '<div class="wordrow">'+words+'</div>';A.appendChild(c);});}

/* ---------- HEATMAPS ---------- */
function ramp(v,max,hue){/* hue: 'brand'|'accent'  secuencial claro->intenso */
  const t=clamp(v/max,0,1);const c=hue==='accent'?[225,129,44]:[35,87,90];
  return `rgba(${c[0]},${c[1]},${c[2]},${0.08+0.92*t})`;}
function diverge(v,max){const t=clamp(v/max,-1,1);
  if(t>=0)return `rgba(35,87,90,${0.06+0.9*t})`;return `rgba(225,129,44,${0.06+0.9*(-t)})`;}
function heatmap(host,M,colfn,fmt){host.innerHTML='';
  const box=el('div','heatbox');const g=el('div','heatg');
  g.appendChild(el('div','corner'));
  SH.forEach(s=>g.appendChild(el('div','xlab',s)));
  for(let a=0;a<14;a++){g.appendChild(el('div','ylab',SH[a]));
    for(let b=0;b<14;b++){const cell=el('div','cell'+(a===b?' diag':''));
      cell.style.background=colfn(M[a][b]);tip(cell,'<b>'+SH[a]+'</b> → '+SH[b]+'<br>'+fmt(M[a][b]));g.appendChild(cell);}}
  box.appendChild(g);host.appendChild(box);}

let modelDone=false;
function drawModel(){if(modelDone)return;modelDone=true;
  const mxW=Math.max(...D.lrW.flat().map(Math.abs));
  heatmap($('#hm-lr'),D.lrW,v=>diverge(v,mxW),v=>'peso '+v.toFixed(2));
  const Sc=D.conf.map((r,a)=>r.map((v,b)=>a===b?0:v));const mxC=Math.max(...Sc.flat());
  heatmap($('#hm-conf'),Sc,v=>ramp(v,mxC,'accent'),v=>'prob '+v.toFixed(2));
  const Oc=D.coo.map((r,a)=>r.map((v,b)=>a===b?0:v));const mxO=Math.max(...Oc.flat());
  heatmap($('#hm-coo'),Oc,v=>ramp(v,mxO,'brand'),v=>'prob '+v.toFixed(2));
  /* comparación de métodos: micro barra + macro marca */
  const M=$('#bars-met');M.innerHTML='';
  D.metodos.forEach(([nm,mi,ma])=>{const row=el('div','bar-row');row.style.gridTemplateColumns='120px 1fr 48px';
    row.appendChild(el('div','lab',nm));const t=el('div','bar-track');t.style.height='16px';
    const f=el('div','bar-fill'+(nm.indexOf('todo')>=0?' acc':''));f.style.width=(mi/0.45*100)+'%';t.appendChild(f);
    const mk=el('div','');mk.style.cssText='position:absolute;top:-2px;bottom:-2px;width:2px;background:var(--tinta);left:'+(ma/0.45*100)+'%';
    mk.style.background='var(--fg)';t.appendChild(mk);tip(t,nm+'<br>micro '+mi.toFixed(3)+' · macro14 '+ma.toFixed(3));
    row.appendChild(t);row.appendChild(el('div','val',mi.toFixed(3)));M.appendChild(row);});
  M.appendChild(el('div','legend','<span><i style="background:var(--brand)"></i>micro-F1</span><span><i style="background:var(--fg);width:3px"></i>macro14</span>'));
  /* F1 por etiqueta: clásico vs mejor, orden por mejor */
  const F=$('#bars-f1');F.innerHTML='';const order=D.f1b.map((v,i)=>[i,v]).sort((a,b)=>b[1]-a[1]);
  order.forEach(([i])=>{const row=el('div','');row.style.cssText='display:grid;grid-template-columns:90px 1fr;gap:8px;align-items:center;margin-bottom:5px;font-size:12px';
    row.appendChild(el('div','lab',SH[i]));const col=el('div','');col.style.cssText='display:flex;flex-direction:column;gap:2px';
    [['clásico',D.f1c[i],'var(--muted)'],['mejor',D.f1b[i],'var(--brand)']].forEach(([nm,v,c])=>{
      const t=el('div','');t.style.cssText='height:7px;background:var(--surf2);border-radius:3px;position:relative';
      const f=el('div','');f.style.cssText='height:100%;border-radius:3px;background:'+c+';width:'+(v*100)+'%';t.appendChild(f);col.appendChild(t);});
    tip(row,SH[i]+'<br>clásico '+D.f1c[i].toFixed(2)+' · mejor '+D.f1b[i].toFixed(2));row.appendChild(col);F.appendChild(row);});
  F.appendChild(el('div','legend','<span><i style="background:var(--muted)"></i>clásico (TF-IDF)</span><span><i style="background:var(--brand)"></i>mejor (e5)</span>'));}

/* ---------- DATOS ---------- */
let dataDone=false;
function drawData(){if(dataDone)return;dataDone=true;
  const ord=D.freq.map((v,i)=>[i,v]).sort((a,b)=>b[1]-a[1]);const mxF=Math.max(...D.freq);
  barList($('#bars-freq'),ord.map(([i,v])=>[SH[i],v/mxF,v,'',false]));
  const mxH=Math.max(...D.hist);const labs=['0 (None)','1','2','3','4','5+'];
  barList($('#bars-hist'),D.hist.map((v,k)=>[labs[k],v/mxH,v,k===0?'acc':'',false]));
  const mxL=Math.max(...D.idiomas.map(a=>a[1]));
  barList($('#bars-lang'),D.idiomas.map(([nm,v])=>[nm,v/mxL,v,nm==='Inglés'?'acc':'',nm==='Inglés']));
  const P=$('#problems');P.innerHTML='';D.problemas.forEach(([pr,so])=>{const r=el('div','');
    r.style.cssText='padding:9px 0;border-bottom:1px solid var(--line)';
    r.innerHTML='<div style="font-weight:600;font-size:13px;color:var(--accent)">'+pr+'</div><div style="font-size:12.5px;color:var(--muted);margin-top:2px">'+so+'</div>';P.appendChild(r);});}

/* ---------- init ---------- */
tiles();curNews=D.noticias[0].id;renderNewsList('');renderNews(D.noticias[0]);
renderPredict(EXAMPLES[0]);$('#inp').value=EXAMPLES[0];
</script>
</body>
</html>"""


if __name__ == "__main__":
    main()
