"""Entrena el cabezal de sentimiento sobre un backbone preentrenado.

Dos modos:
  · Feature extraction (por defecto, --unfreeze-layers 0): el backbone está congelado, así
    que sus embeddings se calculan UNA sola vez y se guardan en cache/. Después el cabezal
    se entrena en segundos por época. Es exactamente equivalente a pasar el texto por el
    backbone en cada época, pero muchísimo más rápido en CPU.
  · Fine-tuning parcial (--unfreeze-layers N): se descongelan las N últimas capas del
    backbone y se entrena de punta a punta (más lento).

Ejemplos:
    python train.py --model beto
    python train.py --model minilm_multi --optimizer SGD
    python train.py --model beto --unfreeze-layers 2 --epochs 3 --name beto_ft2
    python train.py --model beto --limit 200 --epochs 2      # prueba rápida
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import time
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from torch.utils.data import DataLoader, TensorDataset
from transformers import AutoTokenizer

from config import CACHE_DIR, DATA_CSV, muestra_por_clase, LABELS, MAX_LEN, MODELOS, MODELOS_EXTRA, RESULTS_DIR, SEED
from model_architecture import SentimentClassifier, guardar_checkpoint, predecir
from visualization import curvas_entrenamiento, matriz_confusion

torch.set_num_threads(max(1, torch.get_num_threads()))


def fijar_semilla(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def cargar_datos(limit: int | None):
    df = pd.read_csv(DATA_CSV)
    splits = {}
    for s in ["train", "validation", "test"]:
        sub = df[df["split"] == s]
        if limit:
            sub = muestra_por_clase(sub, limit)
        splits[s] = (sub["texto"].tolist(), torch.tensor(sub["etiqueta"].values, dtype=torch.long))
    return splits


def crear_optimizador(nombre: str, model: SentimentClassifier, lr_head: float, lr_backbone: float, wd: float):
    grupos = [{"params": model.head.parameters(), "lr": lr_head}]
    bb = [p for p in model.backbone.parameters() if p.requires_grad]
    if bb:
        grupos.append({"params": bb, "lr": lr_backbone})
    if nombre == "AdamW":
        return torch.optim.AdamW(grupos, weight_decay=wd)
    if nombre == "SGD":
        return torch.optim.SGD(grupos, momentum=0.9, weight_decay=wd)
    if nombre == "RMSprop":
        return torch.optim.RMSprop(grupos, weight_decay=wd)
    raise ValueError(nombre)


# ------------------------------------------------------------- embeddings en caché
@torch.no_grad()
def calcular_embeddings(model, tokenizer, textos, batch_size, max_len):
    model.eval()
    vecs = []
    for i in range(0, len(textos), batch_size):
        enc = tokenizer(textos[i:i + batch_size], padding=True, truncation=True, max_length=max_len, return_tensors="pt")
        vecs.append(model.embed(enc["input_ids"], enc["attention_mask"]))
        if (i // batch_size) % 20 == 0:
            print(f"    {min(i + batch_size, len(textos))}/{len(textos)}", flush=True)
    return torch.cat(vecs)


def embeddings_en_cache(nombre, split, model, tokenizer, textos, args):
    CACHE_DIR.mkdir(exist_ok=True)
    # La huella de los textos evita reutilizar embeddings de otra versión del dataset
    huella = hashlib.sha256("\0".join(textos).encode("utf-8")).hexdigest()[:10]
    ruta = CACHE_DIR / f"{nombre}_{split}_n{len(textos)}_len{args.max_len}_{huella}.pt"
    if ruta.exists():
        return torch.load(ruta), 0.0
    print(f"  Calculando embeddings de {split} ({len(textos)} textos)...")
    t0 = time.time()
    emb = calcular_embeddings(model, tokenizer, textos, args.batch_size_embed, args.max_len)
    torch.save(emb, ruta)
    return emb, time.time() - t0


# ------------------------------------------------------------- evaluación
def metricas(y_true, y_pred):
    return {
        "acc": accuracy_score(y_true, y_pred),
        "f1_macro": f1_score(y_true, y_pred, average="macro"),
        "f1_por_clase": dict(zip(LABELS, f1_score(y_true, y_pred, average=None, labels=[0, 1, 2]).tolist())),
    }


@torch.no_grad()
def evaluar(forward, loader, criterio):
    perdidas, preds, reales = [], [], []
    for *x, y in loader:
        logits = forward(*x)
        perdidas.append(criterio(logits, y).item() * len(y))
        preds.append(logits.argmax(-1))
        reales.append(y)
    preds, reales = torch.cat(preds).numpy(), torch.cat(reales).numpy()
    return sum(perdidas) / len(reales), preds, reales


def medir_inferencia(model, tokenizer, textos, max_len, n=100, repeticiones=3):
    """Tiempo real de punta a punta (tokenizar + backbone + cabezal) para n reseñas."""
    muestra = (textos * ((n // max(len(textos), 1)) + 1))[:n]
    predecir(model, tokenizer, muestra[:8], max_len=max_len)  # calentamiento
    tiempos = []
    for _ in range(repeticiones):
        t0 = time.perf_counter()
        predecir(model, tokenizer, muestra, batch_size=32, max_len=max_len)
        tiempos.append(time.perf_counter() - t0)
    return 1000 * float(np.median(tiempos))


# ------------------------------------------------------------- bucle principal
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="beto", help="clave de config.MODELOS o id de Hugging Face")
    ap.add_argument("--name", default=None, help="nombre del experimento (carpeta en results/)")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--patience", type=int, default=4)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--batch-size-embed", type=int, default=32)
    ap.add_argument("--optimizer", default="AdamW", choices=["AdamW", "SGD", "RMSprop"])
    ap.add_argument("--lr-head", type=float, default=1e-3)
    ap.add_argument("--lr-backbone", type=float, default=2e-5)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--hidden-dim", type=int, default=256)
    ap.add_argument("--dropout", type=float, default=0.3)
    ap.add_argument("--unfreeze-layers", type=int, default=0)
    ap.add_argument("--max-len", type=int, default=MAX_LEN)
    ap.add_argument("--limit", type=int, default=None, help="máx. ejemplos por split (pruebas rápidas)")
    ap.add_argument("--train-limit", type=int, default=None,
                    help="limita SOLO el train (val y test intactos, para comparar en igualdad)")
    ap.add_argument("--seed", type=int, default=SEED)
    args = ap.parse_args()

    fijar_semilla(args.seed)
    todos = {**MODELOS, **MODELOS_EXTRA}
    model_id = todos.get(args.model, args.model)
    nombre = args.name or (args.model if args.unfreeze_layers == 0 else f"{args.model}_ft{args.unfreeze_layers}")
    salida = RESULTS_DIR / nombre
    salida.mkdir(parents=True, exist_ok=True)
    modo = "feature_extraction" if args.unfreeze_layers == 0 else f"fine_tuning_{args.unfreeze_layers}_capas"

    print(f"\n=== {nombre}  ·  {model_id}  ·  {modo} ===")
    datos = cargar_datos(args.limit)
    if args.train_limit:
        df_tr = pd.DataFrame({"texto": datos["train"][0], "etiqueta": datos["train"][1].numpy()})
        df_tr = muestra_por_clase(df_tr, args.train_limit)
        datos["train"] = (df_tr["texto"].tolist(), torch.tensor(df_tr["etiqueta"].values, dtype=torch.long))
    model = SentimentClassifier(model_id, args.hidden_dim, args.dropout, args.unfreeze_layers)
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    print(f"  Parámetros: {model.params_totales():,} totales · {model.params_entrenables():,} entrenables "
          f"({100 * model.params_entrenables() / model.params_totales():.2f} %)")

    criterio = nn.CrossEntropyLoss()
    t_embed = 0.0

    if args.unfreeze_layers == 0:
        tensores = {}
        for s, (textos, y) in datos.items():
            emb, t = embeddings_en_cache(f"{args.model.replace('/', '_')}", s, model, tokenizer, textos, args)
            t_embed += t
            tensores[s] = (emb, y)
        loaders = {s: DataLoader(TensorDataset(*tensores[s]), batch_size=args.batch_size, shuffle=(s == "train"))
                   for s in tensores}
        forward = model.head
        modulo_train = model.head
    else:
        # Padding dinámico: cada lote se rellena solo hasta su reseña más larga (no siempre a 128).
        # Con reseñas de ~28 palabras esto ahorra mucho cómputo en CPU.
        def colate(lote):
            textos = [t for t, _ in lote]
            y = torch.stack([e for _, e in lote])
            enc = tokenizer(textos, padding=True, truncation=True, max_length=args.max_len, return_tensors="pt")
            return enc["input_ids"], enc["attention_mask"], y
        loaders = {s: DataLoader(list(zip(datos[s][0], datos[s][1])), batch_size=args.batch_size,
                                 shuffle=(s == "train"), collate_fn=colate)
                   for s in datos}
        forward = model
        modulo_train = model

    optim = crear_optimizador(args.optimizer, model, args.lr_head, args.lr_backbone, args.weight_decay)

    historial, mejor_f1, mejor_estado, sin_mejora = [], -1.0, None, 0
    t0 = time.time()
    for epoca in range(1, args.epochs + 1):
        te = time.time()
        modulo_train.train()
        if args.unfreeze_layers == 0:
            model.backbone.eval()
        perdida_total, aciertos, n = 0.0, 0, 0
        for *x, y in loaders["train"]:
            optim.zero_grad()
            logits = forward(*x)
            perdida = criterio(logits, y)
            perdida.backward()
            torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
            optim.step()
            perdida_total += perdida.item() * len(y)
            aciertos += (logits.argmax(-1) == y).sum().item()
            n += len(y)

        modulo_train.eval()
        val_loss, vp, vr = evaluar(forward, loaders["validation"], criterio)
        m = metricas(vr, vp)
        historial.append({"epoch": epoca, "train_loss": perdida_total / n, "train_acc": aciertos / n,
                          "val_loss": val_loss, "val_acc": m["acc"], "val_f1_macro": m["f1_macro"],
                          "segundos": round(time.time() - te, 2)})
        print(f"  Época {epoca:2d} | train_loss {perdida_total / n:.4f} | val_loss {val_loss:.4f} | "
              f"val_acc {m['acc']:.4f} | val_F1 {m['f1_macro']:.4f} | {time.time() - te:.1f}s")

        if m["f1_macro"] > mejor_f1 + 1e-4:
            mejor_f1, sin_mejora = m["f1_macro"], 0
            entrenables = {n for n, p in model.named_parameters() if p.requires_grad}
            mejor_estado = {k: v.detach().clone() for k, v in model.state_dict().items() if k in entrenables}
        else:
            sin_mejora += 1
            if sin_mejora >= args.patience:
                print(f"  Early stopping: {args.patience} épocas sin mejorar el F1 de validación")
                break
    t_train = time.time() - t0

    model.load_state_dict(mejor_estado, strict=False)  # solo restauramos lo que se entrenó
    model.eval()
    _, vp, vr = evaluar(forward, loaders["validation"], criterio)
    _, tp, tr = evaluar(forward, loaders["test"], criterio)
    m_val, m_test = metricas(vr, vp), metricas(tr, tp)
    ms_100 = medir_inferencia(model, tokenizer, datos["test"][0], args.max_len)

    guardar_checkpoint(model, salida / "checkpoint.pt", {"max_len": args.max_len, "experimento": nombre})
    curvas_entrenamiento(historial, f"{nombre} · curvas de entrenamiento", salida / "curvas.png")
    matriz_confusion(confusion_matrix(tr, tp, labels=[0, 1, 2]), f"{nombre} · test", salida / "matriz_confusion_test.png")

    informe = {
        "experimento": nombre, "model_name": model_id, "modo": modo,
        "config": {k: v for k, v in vars(args).items()},
        "parametros_totales": model.params_totales(), "parametros_entrenables": model.params_entrenables(),
        "n": {s: len(datos[s][0]) for s in datos},
        "epocas_ejecutadas": len(historial),
        "mejor_epoca": max(historial, key=lambda h: h["val_f1_macro"])["epoch"],
        "tiempo_embeddings_s": round(t_embed, 1), "tiempo_entrenamiento_s": round(t_train, 1),
        "inferencia_ms_100": round(ms_100, 1),
        "validacion": m_val, "test": m_test,
        "classification_report_test": classification_report(tr, tp, target_names=LABELS, output_dict=True),
        "historial": historial,
        "fecha": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    (salida / "report.json").write_text(json.dumps(informe, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"  → val F1 {m_val['f1_macro']:.4f} · test F1 {m_test['f1_macro']:.4f} · "
          f"F1 Neutro {m_test['f1_por_clase']['Neutro']:.4f} · {ms_100:.0f} ms/100 reseñas")
    print(f"  Guardado en {salida}")


if __name__ == "__main__":
    main()
