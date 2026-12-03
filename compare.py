"""Junta los report.json de results/ en una tabla comparativa y elige el mejor modelo.

Criterio de elección: F1 macro en VALIDACIÓN (el test solo confirma, no decide).

    python compare.py
"""
import json

import pandas as pd

from config import RESULTS_DIR
from visualization import comparativa


def cargar_informes() -> pd.DataFrame:
    filas = []
    for ruta in sorted(RESULTS_DIR.glob("*/report.json")):
        if ruta.parent.name.startswith("_"):
            continue
        r = json.loads(ruta.read_text(encoding="utf-8"))
        filas.append({
            "experimento": r["experimento"],
            "modelo": r["model_name"],
            "modo": r["modo"],
            "params_entrenables": r["parametros_entrenables"],
            "f1_macro_val": round(r["validacion"]["f1_macro"], 4),
            "f1_macro_test": round(r["test"]["f1_macro"], 4),
            "acc_test": round(r["test"]["acc"], 4),
            "f1_negativo_test": round(r["test"]["f1_por_clase"]["Negativo"], 4),
            "f1_neutro_test": round(r["test"]["f1_por_clase"]["Neutro"], 4),
            "f1_positivo_test": round(r["test"]["f1_por_clase"]["Positivo"], 4),
            "tiempo_preparacion_s": round(r.get("tiempo_embeddings_s", 0) + r["tiempo_entrenamiento_s"], 1),
            "inferencia_ms_100": r["inferencia_ms_100"],
            "n_train": r["n"]["train"],
        })
    return pd.DataFrame(filas)


def elegir_mejor(df: pd.DataFrame, solo_transformers: bool = True) -> pd.Series:
    candidatos = df[df["modo"] != "ml_clasico"] if solo_transformers else df
    return candidatos.sort_values(["f1_macro_val", "inferencia_ms_100"], ascending=[False, True]).iloc[0]


def main():
    df = cargar_informes()
    if df.empty:
        print("No hay resultados en results/. Ejecuta antes run_experiments.py")
        return
    df = df.sort_values("f1_macro_val", ascending=False).reset_index(drop=True)
    df.to_csv(RESULTS_DIR / "comparativa.csv", index=False)
    comparativa(df, RESULTS_DIR / "comparativa.png")

    mejor = elegir_mejor(df)
    base = df[df["modo"] == "ml_clasico"]
    md = ["# Comparativa de modelos", "",
          "Elección por **F1 macro en validación**; el test es la confirmación final.", "",
          df.to_markdown(index=False), "",
          f"**Ganador:** `{mejor['experimento']}` ({mejor['modelo']}) · "
          f"F1 macro val {mejor['f1_macro_val']:.4f} · test {mejor['f1_macro_test']:.4f} · "
          f"{mejor['inferencia_ms_100']:.0f} ms por 100 reseñas"]
    if not base.empty:
        mejora = 100 * (mejor["f1_macro_test"] - base.iloc[0]["f1_macro_test"])
        md.append(f"\nMejora frente a la línea base TF-IDF: **{mejora:+.1f} puntos** de F1 macro en test.")
    (RESULTS_DIR / "comparativa.md").write_text("\n".join(md), encoding="utf-8")
    (RESULTS_DIR / "mejor_modelo.txt").write_text(mejor["experimento"], encoding="utf-8")

    pd.set_option("display.width", 200)
    print(df[["experimento", "modo", "f1_macro_val", "f1_macro_test", "f1_neutro_test",
              "tiempo_preparacion_s", "inferencia_ms_100"]].to_string(index=False))
    print("\n" + "\n".join(md[-2:] if not base.empty else md[-1:]))


if __name__ == "__main__":
    main()
