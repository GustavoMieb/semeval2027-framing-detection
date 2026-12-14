"""Ajuste fino de xlm-roberta-base (inglés ± otros idiomas), evaluación en inglés por pliegues. Versión script (GPU local).

Autocontenido: solo necesita datos_finetune.csv (generado por src/preparar_colab_ft.py). Guarda probabilidades de prueba y
validación por pliegue; el umbral y las métricas se calculan aparte con el scorer oficial (src/ft_evaluar.py).
Uso:  python ft_local.py --modo en+todo --datos datos_finetune.csv --salida salida_ft [--batch 16] [--max_len 192]
      python ft_local.py --modo en      --datos datos_finetune.csv --salida salida_ft
Si se interrumpe, al relanzar se omiten los pliegues ya terminados.
"""
import argparse
import os
import time

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import f1_score
from sklearn.model_selection import GroupKFold
from torch.utils.data import DataLoader
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

UMBRALES = np.arange(0.10, 0.91, 0.05)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--modo", choices=["en", "en+todo"], required=True)
    ap.add_argument("--datos", default="datos_finetune.csv")
    ap.add_argument("--salida", default="salida_ft")
    ap.add_argument("--modelo", default="xlm-roberta-base")
    ap.add_argument("--max_len", type=int, default=192)
    ap.add_argument("--epocas", type=int, default=4)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--semilla", type=int, default=2718)
    ap.add_argument("--congelar_emb", action="store_true",
                    help="congela la matriz de embeddings de palabras (ahorra ~2 GB de VRAM; recomendado con 4 GB)")
    ap.add_argument("--pos_weight", action="store_true",
                    help="pondera los positivos de cada etiqueta con sqrt((N-pos)/pos) calculado solo en el entrenamiento")
    ap.add_argument("--checkpoint", action="store_true", help="gradient checkpointing (menos VRAM, algo más lento)")
    a = ap.parse_args()
    assert torch.cuda.is_available(), "No hay GPU CUDA: revisa la instalación de torch con CUDA"
    dev = "cuda"
    print("GPU:", torch.cuda.get_device_name(0), "| VRAM GB:", round(torch.cuda.get_device_properties(0).total_memory / 1e9, 1),
          "| torch", torch.__version__, flush=True)
    salida = f"{a.salida}_{a.modo.replace('+', '_')}"
    os.makedirs(salida, exist_ok=True)

    d = pd.read_csv(a.datos)
    ETIQ = list(d.columns[9:])
    assert len(ETIQ) == 14, ETIQ
    en = d[d.idioma == "EN"].reset_index(drop=True)
    ex = d[d.idioma != "EN"].reset_index(drop=True) if a.modo == "en+todo" else d.iloc[0:0]
    print(a.modo, "| inglés:", len(en), "| extras:", len(ex), flush=True)
    tok = AutoTokenizer.from_pretrained(a.modelo)

    class DS(torch.utils.data.Dataset):
        def __init__(self, df):
            self.enc = tok(df.texto.tolist(), truncation=True, max_length=a.max_len)
            self.y = df[ETIQ].values.astype("float32")

        def __len__(self):
            return len(self.y)

        def __getitem__(self, i):
            return {"input_ids": self.enc["input_ids"][i], "attention_mask": self.enc["attention_mask"][i], "y": self.y[i]}

    def collate(b):
        m = max(len(x["input_ids"]) for x in b)
        ids = torch.full((len(b), m), tok.pad_token_id)
        att = torch.zeros((len(b), m), dtype=torch.long)
        for i, x in enumerate(b):
            n = len(x["input_ids"])
            ids[i, :n] = torch.tensor(x["input_ids"])
            att[i, :n] = 1
        return ids, att, torch.tensor(np.stack([x["y"] for x in b]))

    @torch.no_grad()
    def predecir(model, df):
        model.eval()
        P = []
        for ids, att, _ in DataLoader(DS(df), batch_size=64, collate_fn=collate):
            with torch.autocast("cuda", dtype=torch.float16):
                P.append(torch.sigmoid(model(input_ids=ids.to(dev), attention_mask=att.to(dev)).logits.float()).cpu().numpy())
        return np.vstack(P)

    def mejor_umbral(Y, P):
        return max((f1_score(Y, (P >= u).astype(int), average="micro", zero_division=0), u) for u in UMBRALES)

    for k in sorted(en.pliegue.unique()):
        k = int(k)
        ruta = f"{salida}/pliegue{k}.csv"
        if os.path.exists(ruta):
            print("pliegue", k, "ya hecho", flush=True)
            continue
        t0 = time.time()
        torch.manual_seed(a.semilla + k)
        np.random.seed(a.semilla + k)
        tr_en = en[en.pliegue != k].reset_index(drop=True)
        te = en[en.pliegue == k].reset_index(drop=True)
        # Validación interna: un quinto de las noticias del entrenamiento inglés (por grupo); elige época y umbral
        itr, iva = next(GroupKFold(5).split(tr_en, groups=tr_en.grupo))
        va = tr_en.iloc[iva].reset_index(drop=True)
        tr = pd.concat([tr_en.iloc[itr], ex], ignore_index=True)
        model = AutoModelForSequenceClassification.from_pretrained(
            a.modelo, num_labels=len(ETIQ), problem_type="multi_label_classification").to(dev)
        if a.congelar_emb:
            for n_, p_ in model.named_parameters():
                if "word_embeddings" in n_:
                    p_.requires_grad = False
        if a.checkpoint:
            model.gradient_checkpointing_enable()
        dl = DataLoader(DS(tr), batch_size=a.batch, shuffle=True, collate_fn=collate)
        opt = torch.optim.AdamW([p_ for p_ in model.parameters() if p_.requires_grad], lr=a.lr, weight_decay=0.01)
        pasos = a.epocas * len(dl)
        sch = get_linear_schedule_with_warmup(opt, int(0.1 * pasos), pasos)
        scaler = torch.amp.GradScaler()
        pw = None
        if a.pos_weight:
            pos = tr[ETIQ].values.sum(0)
            pw = torch.tensor(np.sqrt((len(tr) - pos) / np.maximum(pos, 1)), dtype=torch.float32, device=dev)
            print("  pos_weight:", np.round(pw.cpu().numpy(), 1).tolist(), flush=True)
        mejor = (-1, None, None, None)
        for ep in range(a.epocas):
            model.train()
            perdida = 0
            for ids, att, y in dl:
                opt.zero_grad()
                with torch.autocast("cuda", dtype=torch.float16):
                    logits = model(input_ids=ids.to(dev), attention_mask=att.to(dev)).logits
                loss = torch.nn.functional.binary_cross_entropy_with_logits(logits.float(), y.to(dev), pos_weight=pw)
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(opt)
                scaler.update()
                sch.step()
                perdida += loss.item()
            Pva = predecir(model, va)
            f1, u = mejor_umbral(va[ETIQ].values, Pva)
            print(f"  pliegue {k} época {ep + 1}: pérdida {perdida / len(dl):.4f} | val micro-F1 (14 etiquetas) {f1:.4f} @ {u:.2f}"
                  f" | {time.time() - t0:.0f} s | pico VRAM {torch.cuda.max_memory_allocated() / 1e9:.2f} GB", flush=True)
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
        del model, opt
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
