"""Línea base clásica: TF-IDF (palabras 1-2 gramas) + Regresión Logística.

Sirve para demostrar con números cuánto aporta el Transfer Learning frente al ML clásico.
El hiperparámetro C se elige con el F1 macro de VALIDACIÓN; el test solo se mira al final.

    python baseline.py
"""
import argparse
import json
import pickle
import time

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.pipeline import make_pipeline

from config import DATA_CSV, LABELS, RESULTS_DIR, SEED, muestra_por_clase
from visualization import matriz_confusion


def metricas(y, p):
    return {"acc": accuracy_score(y, p), "f1_macro": f1_score(y, p, average="macro"),
            "f1_por_clase": dict(zip(LABELS, f1_score(y, p, average=None, labels=[0, 1, 2]).tolist()))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()

    df = pd.read_csv(DATA_CSV)
    sp = {}
    for s in ["train", "validation", "test"]:
        sub = df[df["split"] == s]
        if args.limit:
            sub = muestra_por_clase(sub, args.limit)
        sp[s] = (sub["texto"].tolist(), sub["etiqueta"].values)

    nombre = "tfidf_logreg"
    salida = RESULTS_DIR / nombre
    salida.mkdir(parents=True, exist_ok=True)
    print(f"\n=== {nombre} (línea base clásica) ===")

    mejor = None
    t0 = time.time()
    for C in [0.25, 0.5, 1, 2, 4, 8]:
        pipe = make_pipeline(
            TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True, strip_accents=None, lowercase=True),
            LogisticRegression(C=C, max_iter=2000, random_state=SEED),
        )
        pipe.fit(*sp["train"])
        f1 = f1_score(sp["validation"][1], pipe.predict(sp["validation"][0]), average="macro")
        print(f"  C={C:<5} val F1 {f1:.4f}")
        if mejor is None or f1 > mejor[0]:
            mejor = (f1, C, pipe)
    t_train = time.time() - t0
    _, C, pipe = mejor

    pv, pt = pipe.predict(sp["validation"][0]), pipe.predict(sp["test"][0])
    muestra = (sp["test"][0] * 2)[:100]
    tiempos = []
    for _ in range(3):
        t = time.perf_counter()
        pipe.predict_proba(muestra)
        tiempos.append(time.perf_counter() - t)

    with open(salida / "pipeline.pkl", "wb") as f:
        pickle.dump(pipe, f)
    matriz_confusion(confusion_matrix(sp["test"][1], pt, labels=[0, 1, 2]), f"{nombre} · test", salida / "matriz_confusion_test.png")

    informe = {
        "experimento": nombre, "model_name": "TF-IDF (1-2 gramas) + LogisticRegression", "modo": "ml_clasico",
        "config": {"C": C, "ngram_range": [1, 2], "min_df": 2},
        "parametros_totales": int(pipe[-1].coef_.size + pipe[-1].intercept_.size),
        "parametros_entrenables": int(pipe[-1].coef_.size + pipe[-1].intercept_.size),
        "n": {s: len(sp[s][0]) for s in sp},
        "tiempo_embeddings_s": 0.0, "tiempo_entrenamiento_s": round(t_train, 1),
        "inferencia_ms_100": round(1000 * float(np.median(tiempos)), 1),
        "validacion": metricas(sp["validation"][1], pv), "test": metricas(sp["test"][1], pt),
        "classification_report_test": classification_report(sp["test"][1], pt, target_names=LABELS, output_dict=True),
    }
    (salida / "report.json").write_text(json.dumps(informe, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"  → mejor C={C} · val F1 {informe['validacion']['f1_macro']:.4f} · test F1 {informe['test']['f1_macro']:.4f}")


if __name__ == "__main__":
    main()
