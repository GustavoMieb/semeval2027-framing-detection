"""Genera notebooks/colab_finetune.ipynb (ajuste fino multilingüe por pliegues, para Colab con GPU)."""
import json
from pathlib import Path

RAIZ = Path(__file__).resolve().parent.parent
celdas = []


def md(t):
    celdas.append({"cell_type": "markdown", "metadata": {}, "source": t.strip("\n").splitlines(True)})


def code(t):
    celdas.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
                   "source": t.strip("\n").splitlines(True)})


md("""
# Ajuste fino de un transformer multilingüe (SemEval 2027 Task 9, Subtask 1, inglés)
Entrena `xlm-roberta-base` con **inglés (+ otros idiomas opcionalmente)** y evalúa **solo en inglés**, con los 5 pliegues por noticia
de `folds.csv`. El notebook **no usa el scorer oficial**: guarda probabilidades del pliegue de prueba y de una validación interna;
el umbral y las métricas se calculan localmente con el scorer (`src/ft_evaluar.py`).

**Uso:** (1) Entorno de ejecución → GPU (T4). (2) Subir `datos_finetune.csv`. (3) Elegir `MODO` y ejecutar todo.
Ejecutar una vez con `MODO="en"` y otra con `MODO="en+todo"`. Los datos son privados: no compartir el archivo ni la salida.
""")
code("""
import torch
print("GPU disponible:", torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else "")
assert torch.cuda.is_available(), "Activa una GPU: Entorno de ejecución -> Cambiar tipo de entorno -> T4 GPU"
""")
code("""
from google.colab import files
import os
if not os.path.exists("datos_finetune.csv"):
    files.upload()   # selecciona datos_finetune.csv
""")
code("""
import os, time, json, numpy as np, pandas as pd, torch
from torch.utils.data import DataLoader
from transformers import AutoTokenizer, AutoModelForSequenceClassification, get_linear_schedule_with_warmup
from sklearn.model_selection import GroupKFold
from sklearn.metrics import f1_score

MODO = "en+todo"          # "en" (solo inglés) o "en+todo" (inglés + 7803 párrafos de otros idiomas)
MODELO = "xlm-roberta-base"
MAX_LEN, EPOCAS, LR, BATCH, SEMILLA = 192, 4, 2e-5, 16, 2718
UMBRALES = np.arange(0.10, 0.91, 0.05)
SALIDA = f"salida_{MODO.replace('+', '_')}"
os.makedirs(SALIDA, exist_ok=True)

d = pd.read_csv("datos_finetune.csv")
ETIQ = list(d.columns[9:])
assert len(ETIQ) == 14, ETIQ
en = d[d.idioma == "EN"].reset_index(drop=True)
ex = d[d.idioma != "EN"].reset_index(drop=True) if MODO == "en+todo" else d.iloc[0:0]
print(MODO, "| inglés:", len(en), "| extras:", len(ex), "| etiquetas:", ETIQ)
tok = AutoTokenizer.from_pretrained(MODELO)
""")
code("""
dev = "cuda"

class DS(torch.utils.data.Dataset):
    def __init__(self, df):
        self.enc = tok(df.texto.tolist(), truncation=True, max_length=MAX_LEN)
        self.y = df[ETIQ].values.astype("float32")
    def __len__(self): return len(self.y)
    def __getitem__(self, i):
        return {"input_ids": self.enc["input_ids"][i], "attention_mask": self.enc["attention_mask"][i], "y": self.y[i]}

def collate(b):
    m = max(len(x["input_ids"]) for x in b)
    ids = torch.full((len(b), m), tok.pad_token_id); att = torch.zeros((len(b), m), dtype=torch.long)
    for i, x in enumerate(b):
        n = len(x["input_ids"]); ids[i, :n] = torch.tensor(x["input_ids"]); att[i, :n] = 1
    return ids, att, torch.tensor(np.stack([x["y"] for x in b]))

@torch.no_grad()
def predecir(model, df):
    model.eval(); P = []
    for ids, att, _ in DataLoader(DS(df), batch_size=64, collate_fn=collate):
        with torch.autocast("cuda", dtype=torch.float16):
            P.append(torch.sigmoid(model(input_ids=ids.to(dev), attention_mask=att.to(dev)).logits.float()).cpu().numpy())
    return np.vstack(P)

def mejor_umbral(Y, P):
    return max(((f1_score(Y, (P >= u).astype(int), average="micro", zero_division=0), u) for u in UMBRALES))

def entrenar_pliegue(k):
    ruta = f"{SALIDA}/pliegue{k}.csv"
    if os.path.exists(ruta):
        print("pliegue", k, "ya hecho"); return
    t0 = time.time()
    torch.manual_seed(SEMILLA + k); np.random.seed(SEMILLA + k)
    tr_en = en[en.pliegue != k].reset_index(drop=True)
    te = en[en.pliegue == k].reset_index(drop=True)
    # validación interna: un quinto de las noticias del entrenamiento inglés (por grupo); sirve para elegir época y umbral
    itr, iva = next(GroupKFold(5).split(tr_en, groups=tr_en.grupo))
    va = tr_en.iloc[iva].reset_index(drop=True)
    tr = pd.concat([tr_en.iloc[itr], ex], ignore_index=True)
    model = AutoModelForSequenceClassification.from_pretrained(
        MODELO, num_labels=len(ETIQ), problem_type="multi_label_classification").to(dev)
    dl = DataLoader(DS(tr), batch_size=BATCH, shuffle=True, collate_fn=collate)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)
    pasos = EPOCAS * len(dl)
    sch = get_linear_schedule_with_warmup(opt, int(0.1 * pasos), pasos)
    scaler = torch.amp.GradScaler()
    mejor = (-1, None, None, None)
    for ep in range(EPOCAS):
        model.train(); perdida = 0
        for ids, att, y in dl:
            opt.zero_grad()
            with torch.autocast("cuda", dtype=torch.float16):
                logits = model(input_ids=ids.to(dev), attention_mask=att.to(dev)).logits
            loss = torch.nn.functional.binary_cross_entropy_with_logits(logits.float(), y.to(dev))
            scaler.scale(loss).backward(); scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt); scaler.update(); sch.step(); perdida += loss.item()
        Pva = predecir(model, va)
        f1, u = mejor_umbral(va[ETIQ].values, Pva)
        print(f"  pliegue {k} época {ep + 1}: pérdida {perdida / len(dl):.4f} | val micro-F1 (14 etiquetas) {f1:.4f} @ {u:.2f}", flush=True)
        if f1 > mejor[0]:
            mejor = (f1, ep + 1, Pva, predecir(model, te))
    f1, ep, Pva, Pte = mejor
    out = pd.concat([te[["doc_id", "inicio", "fin", "pliegue"]].assign(split="test"),
                     va[["doc_id", "inicio", "fin", "pliegue"]].assign(split="val")], ignore_index=True)
    P = np.vstack([Pte, Pva])
    for j, e in enumerate(ETIQ):
        out["p_" + e] = P[:, j]
    out["epoca"] = ep
    out.to_csv(ruta, index=False)
    print(f"pliegue {k} listo: mejor época {ep}, {time.time() - t0:.0f} s", flush=True)
    del model, opt; torch.cuda.empty_cache()
""")
md("""
## Ejecutar los 5 pliegues
Cada pliegue guarda su archivo; si la sesión se corta, se vuelve a ejecutar la celda y se omiten los pliegues terminados.
""")
code("""
for k in sorted(en.pliegue.unique()):
    entrenar_pliegue(int(k))
""")
code("""
import shutil
shutil.make_archive(SALIDA, "zip", SALIDA)
files.download(SALIDA + ".zip")
""")
nb = {"cells": celdas, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
      "language_info": {"name": "python"}, "accelerator": "GPU"}, "nbformat": 4, "nbformat_minor": 5}
(RAIZ / "notebooks" / "colab_finetune.ipynb").write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")
print("notebooks/colab_finetune.ipynb generado")
