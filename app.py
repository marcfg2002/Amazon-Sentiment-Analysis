"""Dashboard Streamlit: analiza el sentimiento de reseñas de Amazon.

    streamlit run app.py

Entrada: reseñas pegadas (una por línea) o un CSV con una columna de texto.
(No se descargan reseñas directamente de Amazon: su web lo bloquea y sus condiciones de uso lo prohíben.)
"""
import json
import pickle

import pandas as pd
import streamlit as st

from config import LABELS, RESULTS_DIR
from visualization import COLOR_CLASE, reparto_clases

st.set_page_config(page_title="Sentimiento en reseñas de Amazon", page_icon="🛒", layout="wide")


# ------------------------------------------------------------------ modelos disponibles
def experimentos_disponibles():
    exps = {}
    for d in sorted(RESULTS_DIR.glob("*")):
        if d.name.startswith("_") or not (d / "report.json").exists():
            continue
        r = json.loads((d / "report.json").read_text(encoding="utf-8"))
        if (d / "checkpoint.pt").exists() or (d / "pipeline.pkl").exists():
            exps[d.name] = r
    return exps


@st.cache_resource(show_spinner="Cargando modelo…")
def cargar(nombre: str):
    d = RESULTS_DIR / nombre
    if (d / "pipeline.pkl").exists():
        with open(d / "pipeline.pkl", "rb") as f:
            return "sklearn", pickle.load(f), None, None
    from model_architecture import cargar_checkpoint
    model, tok, ck = cargar_checkpoint(d / "checkpoint.pt")
    return "torch", model, tok, ck.get("max_len", 128)


def clasificar(nombre: str, textos: list[str]) -> pd.DataFrame:
    tipo, model, tok, max_len = cargar(nombre)
    if tipo == "sklearn":
        probs = model.predict_proba(textos)
    else:
        from model_architecture import predecir
        probs = predecir(model, tok, textos, max_len=max_len).numpy()
    df = pd.DataFrame(probs, columns=[f"p_{l}" for l in LABELS])
    df.insert(0, "texto", textos)
    df.insert(1, "sentimiento", [LABELS[i] for i in probs.argmax(1)])
    df.insert(2, "confianza", probs.max(1).round(3))
    df["polaridad"] = (df["p_Positivo"] - df["p_Negativo"]).round(3)   # -1 muy negativa · +1 muy positiva
    return df


# ------------------------------------------------------------------ interfaz
st.title("🛒 Análisis de sentimiento en reseñas de Amazon")
st.caption("Transfer Learning: backbone Transformer preentrenado + cabezal propio en PyTorch · 3 clases")

exps = experimentos_disponibles()
if not exps:
    st.error("No hay modelos entrenados en `results/`. Ejecuta primero `python run_experiments.py`.")
    st.stop()

mejor = (RESULTS_DIR / "mejor_modelo.txt").read_text(encoding="utf-8").strip() \
    if (RESULTS_DIR / "mejor_modelo.txt").exists() else next(iter(exps))
nombres = list(exps)

with st.sidebar:
    st.header("Modelo")
    elegido = st.selectbox("Experimento", nombres, index=nombres.index(mejor) if mejor in nombres else 0,
                           format_func=lambda n: f"{n} ⭐" if n == mejor else n)
    r = exps[elegido]
    st.metric("F1 macro (test)", f"{r['test']['f1_macro']:.3f}")
    st.metric("F1 clase Neutro (test)", f"{r['test']['f1_por_clase']['Neutro']:.3f}")
    st.caption(f"`{r['model_name']}` · {r['modo']} · {r['inferencia_ms_100']:.0f} ms / 100 reseñas")
    if (RESULTS_DIR / "comparativa.png").exists():
        with st.expander("Ver comparativa de modelos"):
            st.image(str(RESULTS_DIR / "comparativa.png"))

tab_texto, tab_csv = st.tabs(["✍️ Pegar reseñas", "📄 Subir CSV"])
textos = []
with tab_texto:
    ejemplo = ("Llegó rapidísimo y funciona de maravilla, lo recomiendo 100%\n"
               "Está bien para el precio, aunque el material es algo endeble\n"
               "Se rompió a la semana. No lo compréis, una estafa\n"
               "Cumple su función, ni más ni menos")
    entrada = st.text_area("Una reseña por línea", ejemplo, height=180)
    if st.button("Analizar", type="primary"):
        textos = [t.strip() for t in entrada.splitlines() if t.strip()]
with tab_csv:
    archivo = st.file_uploader("CSV con reseñas", type="csv")
    if archivo is not None:
        df_in = pd.read_csv(archivo)
        col = st.selectbox("Columna con el texto", df_in.columns)
        if st.button("Analizar CSV", type="primary"):
            textos = df_in[col].dropna().astype(str).tolist()

if textos:
    with st.spinner(f"Clasificando {len(textos)} reseñas…"):
        res = clasificar(elegido, textos)
    st.session_state["res"] = res

res = st.session_state.get("res")
if res is not None:
    conteos = {l: int((res["sentimiento"] == l).sum()) for l in LABELS}
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Reseñas", len(res))
    c2.metric("Positivas", f"{conteos['Positivo'] / len(res):.0%}")
    c3.metric("Neutras", f"{conteos['Neutro'] / len(res):.0%}")
    c4.metric("Negativas", f"{conteos['Negativo'] / len(res):.0%}")

    izq, der = st.columns([1, 1])
    with izq:
        st.subheader("Reparto de sentimiento")
        st.pyplot(reparto_clases(conteos))
    with der:
        st.subheader("Polaridad media")
        st.metric("De -1 (muy negativa) a +1 (muy positiva)", f"{res['polaridad'].mean():+.2f}")
        st.caption("Polaridad = P(Positivo) − P(Negativo). Las reseñas con confianza < 0,5 "
                   "son dudosas: conviene revisarlas a mano.")
        st.metric("Reseñas dudosas (confianza < 0,5)", int((res["confianza"] < 0.5).sum()))

    st.subheader("Detalle")
    st.dataframe(
        res.style.map(lambda v: f"color: {COLOR_CLASE.get(v, 'inherit')}; font-weight: 600", subset=["sentimiento"]),
        hide_index=True,
    )
    st.download_button("⬇️ Descargar CSV", res.to_csv(index=False).encode("utf-8"),
                       "sentimiento_resenas.csv", "text/csv")
