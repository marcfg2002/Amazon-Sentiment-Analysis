"""Configuración central del proyecto: rutas, clases y modelos candidatos."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
CACHE_DIR = ROOT / "cache"          # embeddings precomputados (.pt)
RESULTS_DIR = ROOT / "results"      # checkpoints, informes y gráficas

DATA_CSV = DATA_DIR / "amazon_es_3clases.csv"

# Dataset: copia pública del Multilingual Amazon Reviews Corpus (parte en español).
# El original "amazon_reviews_multi" está retirado de Hugging Face.
HF_DATASET = "SetFit/amazon_reviews_multi_es"

LABELS = ["Negativo", "Neutro", "Positivo"]
LABEL2ID = {name: i for i, name in enumerate(LABELS)}

# En el dataset, label 0..4 corresponde a 1..5 estrellas.
def estrellas_a_clase(estrellas: int) -> int:
    """1-2★ → Negativo (0) · 3★ → Neutro (1) · 4-5★ → Positivo (2)."""
    if estrellas <= 2:
        return 0
    if estrellas == 3:
        return 1
    return 2

# Modelos candidatos que se comparan (nombre corto → checkpoint de Hugging Face).
MODELOS = {
    "beto": "dccuchile/bert-base-spanish-wwm-cased",
    "distilbert_es": "dccuchile/distilbert-base-spanish-uncased",
    "minilm_multi": "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
}

# Experimento opcional: modelo de redes sociales (para demostrar que no encaja con reseñas).
MODELOS_EXTRA = {
    "robertuito": "pysentimiento/robertuito-base-uncased",
}

SEED = 42
MAX_LEN = 128   # las reseñas son más largas que un tuit; 128 tokens cubre la gran mayoría


def muestra_por_clase(df, n_total: int):
    """Submuestra equilibrada (n_total // 3 por clase) para pruebas rápidas con --limit."""
    n = n_total // 3
    return df.groupby("etiqueta").sample(n=min(n, df["etiqueta"].value_counts().min()), random_state=SEED)
