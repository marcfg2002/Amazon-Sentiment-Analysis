"""Descarga las reseñas de Amazon en español, las pasa a 3 clases y crea un CSV equilibrado.

Uso:
    python prepare_data.py                       # 3000/clase train, 500 val, 1000 test
    python prepare_data.py --train-per-class 1000 --val-per-class 200 --test-per-class 500
"""
import argparse
import json
import re

import pandas as pd
from huggingface_hub import hf_hub_download

from config import DATA_CSV, DATA_DIR, HF_DATASET, LABELS, SEED, estrellas_a_clase

URL_RE = re.compile(r"https?://\S+|www\.\S+")


def limpiar(texto: str) -> str:
    # Quitamos URLs y espacios sobrantes. Conservamos acentos, emojis, mayúsculas y
    # signos (!!!, ??) porque aportan señal de sentimiento.
    texto = URL_RE.sub(" ", str(texto))
    return re.sub(r"\s+", " ", texto).strip()


def cargar_split(split: str) -> pd.DataFrame:
    ruta = hf_hub_download(HF_DATASET, f"{split}.jsonl", repo_type="dataset")
    df = pd.read_json(ruta, lines=True)
    df["estrellas"] = df["label"].astype(int) + 1          # 0..4 → 1..5
    df["etiqueta"] = df["estrellas"].map(estrellas_a_clase)
    df["texto"] = df["text"].map(limpiar)
    df = df[df["texto"].str.len() >= 10].drop_duplicates("texto")
    return df[["id", "texto", "estrellas", "etiqueta"]]


def equilibrar(df: pd.DataFrame, n_por_clase: int) -> pd.DataFrame:
    """Misma cantidad de ejemplos por clase.

    Para Negativo y Positivo se toma la mitad de cada estrella (1★/2★ y 4★/5★),
    así no se pierde la variedad de matices dentro de cada clase.
    """
    partes = []
    for clase in range(3):
        sub = df[df["etiqueta"] == clase]
        estrellas = sorted(sub["estrellas"].unique())
        n_estrella = n_por_clase // len(estrellas)
        for e in estrellas:
            bloque = sub[sub["estrellas"] == e]
            partes.append(bloque.sample(min(n_estrella, len(bloque)), random_state=SEED))
    return pd.concat(partes).sample(frac=1, random_state=SEED).reset_index(drop=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-per-class", type=int, default=3000)
    ap.add_argument("--val-per-class", type=int, default=500)
    ap.add_argument("--test-per-class", type=int, default=1000)
    args = ap.parse_args()

    tamanos = {"train": args.train_per_class, "validation": args.val_per_class, "test": args.test_per_class}
    bloques = []
    for split, n in tamanos.items():
        print(f"Descargando {split}...")
        df = equilibrar(cargar_split(split), n)
        df["split"] = split
        bloques.append(df)

    datos = pd.concat(bloques, ignore_index=True)
    DATA_DIR.mkdir(exist_ok=True)
    datos.to_csv(DATA_CSV, index=False)

    resumen = {
        split: {LABELS[k]: int(v) for k, v in g["etiqueta"].value_counts().sort_index().items()}
        for split, g in datos.groupby("split")
    }
    ficha = {
        "dataset": HF_DATASET,
        "origen": "Multilingual Amazon Reviews Corpus (Keung et al., 2020), parte en español (amazon.es)",
        "mapeo": "1-2★ Negativo · 3★ Neutro · 4-5★ Positivo",
        "equilibrado": "mismo número de ejemplos por clase en cada split",
        "limpieza": "se quitan URLs, espacios redundantes, textos < 10 caracteres y duplicados; se conservan acentos, emojis y signos",
        "conteos": resumen,
        "longitud_media_palabras": round(datos["texto"].str.split().str.len().mean(), 1),
    }
    (DATA_DIR / "dataset_card.json").write_text(json.dumps(ficha, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(ficha, indent=2, ensure_ascii=False))
    print(f"\nGuardado en {DATA_CSV}")


if __name__ == "__main__":
    main()
