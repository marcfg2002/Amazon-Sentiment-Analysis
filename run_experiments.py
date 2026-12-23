"""Lanza todos los experimentos seguidos y genera la comparativa.

    python run_experiments.py                  # línea base + BETO + DistilBERT-es + MiniLM
    python run_experiments.py --finetune       # + fine-tuning parcial (2 capas) del ganador
    python run_experiments.py --extra          # + robertuito (experimento de control)
    python run_experiments.py --quick          # prueba rápida con 300 ejemplos por split

Los embeddings se guardan en cache/, así que relanzar es casi instantáneo.
"""
import argparse
import re
import subprocess
import sys

from config import MODELOS, MODELOS_EXTRA, RESULTS_DIR


def lanzar(cmd):
    print("\n$ " + " ".join(cmd), flush=True)
    subprocess.run([sys.executable, *cmd], check=True)


def modelo_base(experimento: str) -> str:
    """'beto_ft2' → 'beto': si ya ganó una versión con fine-tuning, se parte de su modelo base."""
    return re.sub(r"_ft\d+$", "", experimento)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--finetune", action="store_true", help="fine-tuning parcial del mejor modelo")
    ap.add_argument("--ft-layers", type=int, default=2)
    ap.add_argument("--ft-epochs", type=int, default=3)
    ap.add_argument("--ft-train-limit", type=int, default=3000,
                    help="reseñas de train para el fine-tuning (en CPU es lento; val/test no se tocan)")
    ap.add_argument("--extra", action="store_true", help="incluir robertuito")
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()

    limite = ["--limit", "300"] if args.quick else []

    lanzar(["baseline.py", *limite])
    modelos = {**MODELOS, **(MODELOS_EXTRA if args.extra else {})}
    for clave in modelos:
        lanzar(["train.py", "--model", clave, *limite])

    lanzar(["compare.py"])

    if args.finetune:
        ganador = (RESULTS_DIR / "mejor_modelo.txt").read_text(encoding="utf-8").strip()
        mejor = modelo_base(ganador)
        lanzar(["train.py", "--model", mejor, "--unfreeze-layers", str(args.ft_layers),
                "--epochs", str(args.ft_epochs), "--patience", "2",
                "--train-limit", str(args.ft_train_limit), *limite])
        lanzar(["compare.py"])


if __name__ == "__main__":
    main()
