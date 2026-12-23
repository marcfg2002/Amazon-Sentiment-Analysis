"""Dashboard Streamlit: analiza el sentimiento de reseñas de Amazon.

    streamlit run app.py

Entrada: una URL (fichero de datos o página con reseñas) o reseñas pegadas, una por línea.
"""
import html
import json

import altair as alt
import pandas as pd
import streamlit as st

from config import LABELS, RESULTS_DIR
from fuentes_url import ErrorURL, es_amazon, resenas_desde_url

st.set_page_config(page_title="Sentimiento en reseñas de Amazon", page_icon="🛒", layout="wide")

COLOR = {"Positivo": "#1f9d6b", "Neutro": "#8a8f98", "Negativo": "#e0543a"}
FONDO = {"Positivo": "#e7f6ef", "Neutro": "#f0f1f3", "Negativo": "#fdecea"}
NOMBRE = {"beto": "BETO", "beto_ft2": "BETO + fine-tuning", "distilbert_es": "DistilBERT-es",
          "minilm_multi": "MiniLM multilingüe", "tfidf_logreg": "TF-IDF + Regresión logística"}

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');
html, body, [class*="css"], .stApp, .stMarkdown, button, input, textarea { font-family: 'Inter', system-ui, sans-serif; }
.stApp { background: #f6f7f9; }
.block-container { padding-top: 2.2rem; max-width: 1180px; }
[data-testid="stSidebar"] { background: #131921; }
[data-testid="stSidebar"] * { color: #e8eaed !important; }
[data-testid="stSidebar"] [data-testid="stSelectbox"] [role="group"] { background: #232f3e !important; border-color: #3a4553 !important; }
[data-testid="stSidebar"] [data-testid="stSelectbox"] input { color: #fff !important; -webkit-text-fill-color: #fff; font-weight: 600; }
[data-testid="stSidebar"] code { background: #232f3e; color: #febd69 !important; }
[data-testid="stHeader"] { background: transparent; }
[data-testid="stSidebar"] [data-testid="stMetricValue"] { color: #febd69 !important; }
.hero { background: linear-gradient(120deg, #131921 0%, #232f3e 100%); color: #fff; border-radius: 20px;
        padding: 30px 34px; margin-bottom: 22px; position: relative; overflow: hidden; }
.hero h1 { color: #fff; font-size: 2.15rem; font-weight: 800; letter-spacing: -.02em; margin: 0 0 6px; }
.hero p { color: #c8ced6; font-size: 1.02rem; margin: 0; max-width: 60ch; }
.hero .pill { display: inline-block; background: #febd69; color: #131921; font-weight: 700; font-size: .8rem;
              padding: 4px 12px; border-radius: 999px; margin-bottom: 14px; }
.hero .smile { position: absolute; right: 34px; bottom: 18px; width: 120px; opacity: .9 }
.kpis { display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 14px; margin: 6px 0 18px; }
.kpi { background: #fff; border-radius: 16px; padding: 16px 18px; border: 1px solid #e6e8ec; }
.kpi .v { font-size: 1.9rem; font-weight: 800; letter-spacing: -.02em; line-height: 1.1; }
.kpi .l { color: #5f6670; font-size: .88rem; font-weight: 500; }
.kpi.pos { border-top: 4px solid #1f9d6b } .kpi.neu { border-top: 4px solid #8a8f98 } .kpi.neg { border-top: 4px solid #e0543a }
.kpi.tot { border-top: 4px solid #131921 }
.card { background: #fff; border: 1px solid #e6e8ec; border-radius: 16px; padding: 18px 20px; }
.card h3 { font-size: 1.02rem; margin: 0 0 10px; font-weight: 700; }
.pol { height: 14px; border-radius: 999px; background: linear-gradient(90deg, #e0543a, #c9ccd1 50%, #1f9d6b); position: relative; margin: 26px 0 8px; }
.pol .m { position: absolute; top: -7px; width: 4px; height: 28px; background: #131921; border-radius: 2px; }
.pol-l { display: flex; justify-content: space-between; color: #5f6670; font-size: .8rem; }
.big { font-size: 2.4rem; font-weight: 800; letter-spacing: -.02em; }
.rev { background: #fff; border: 1px solid #e6e8ec; border-left: 5px solid var(--c); border-radius: 12px;
       padding: 12px 16px; margin-bottom: 10px; }
.rev .top { display: flex; align-items: center; gap: 10px; margin-bottom: 6px; }
.rev .tag { background: var(--bg); color: var(--c); font-weight: 700; font-size: .78rem; padding: 3px 10px; border-radius: 999px; }
.rev .conf { color: #5f6670; font-size: .8rem; }
.rev .bar { flex: 1; max-width: 140px; height: 6px; background: #eef0f3; border-radius: 9px; overflow: hidden; }
.rev .bar i { display: block; height: 100%; background: var(--c); }
.rev .txt { color: #1d2329; font-size: .95rem; line-height: 1.45; }
[data-testid="stCaptionContainer"] { opacity: 1; }
.stTabs [role="tablist"] { gap: 6px; }
.stTabs [role="tab"] { background: #fff; border: 1px solid #e6e8ec; border-radius: 10px; padding: 8px 16px !important; }
.stTabs [aria-selected="true"] { background: #131921; border-color: #131921; }
.stTabs [aria-selected="true"] p { color: #fff !important; }
.stTabs [data-baseweb="tab-highlight"], .stTabs [data-baseweb="tab-border"] { display: none; }
div.stButton > button[kind="primary"] { background: #febd69; color: #131921; border: 0; font-weight: 700; border-radius: 10px; }
div.stButton > button[kind="primary"]:hover { background: #f3a847; color: #131921; }
@media (max-width: 800px) { .kpis { grid-template-columns: repeat(2, minmax(0, 1fr)); } .hero .smile { display: none } }
</style>
""", unsafe_allow_html=True)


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
        import pickle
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


def lista_de_resenas(textos) -> list[str]:
    return [t.strip() for t in textos if t.strip()]


# ------------------------------------------------------------------ barra lateral
exps = experimentos_disponibles()
if not exps:
    st.error("No hay modelos entrenados en `results/`. Ejecuta primero `python run_experiments.py`.")
    st.stop()

mejor = (RESULTS_DIR / "mejor_modelo.txt").read_text(encoding="utf-8").strip() \
    if (RESULTS_DIR / "mejor_modelo.txt").exists() else next(iter(exps))
nombres = list(exps)

with st.sidebar:
    st.markdown("### 🧠 Modelo")
    elegido = st.selectbox("Modelo", nombres, index=nombres.index(mejor) if mejor in nombres else 0,
                           format_func=lambda n: f"{NOMBRE.get(n, n)}{'  ⭐' if n == mejor else ''}",
                           label_visibility="collapsed")
    r = exps[elegido]
    c1, c2 = st.columns(2)
    c1.metric("F1 macro", f"{r['test']['f1_macro']:.3f}")
    c2.metric("F1 Neutro", f"{r['test']['f1_por_clase']['Neutro']:.3f}")
    st.caption(f"`{r['model_name']}`\n\n{r['inferencia_ms_100']:.0f} ms por 100 reseñas en CPU")
    st.markdown("---")
    st.caption("⭐ = ganador de la comparativa (mejor F1 macro en validación).")
    if (RESULTS_DIR / "comparativa.png").exists():
        with st.expander("Ver comparativa de modelos"):
            st.image(str(RESULTS_DIR / "comparativa.png"))


# ------------------------------------------------------------------ cabecera y entrada
st.markdown(f"""
<div class="hero">
  <span class="pill">PLN · Transfer Learning · {html.escape(NOMBRE.get(elegido, elegido))}</span>
  <h1>¿Qué opinan los clientes?</h1>
  <p>Clasifica reseñas en español como <b>positivas</b>, <b>neutras</b> o <b>negativas</b>
  con un Transformer preentrenado y un cabezal propio entrenado con 9.000 reseñas de Amazon.</p>
  <svg class="smile" viewBox="0 0 120 40"><path d="M6 8 Q60 46 114 8" stroke="#febd69" stroke-width="7" fill="none" stroke-linecap="round"/><path d="M100 4 L116 7 L109 21" stroke="#febd69" stroke-width="7" fill="none" stroke-linecap="round" stroke-linejoin="round"/></svg>
</div>
""", unsafe_allow_html=True)

EJEMPLO = ("Llegó rapidísimo y funciona de maravilla, lo recomiendo 100%\n"
           "Está bien para el precio, aunque el material es algo endeble\n"
           "Se rompió a la semana. No lo compréis, una estafa\n"
           "Cumple su función, ni más ni menos\n"
           "La batería dura muchísimo y la pantalla se ve genial\n"
           "El envío tardó tres semanas y llegó con la caja rota")

textos, origen = [], None
tab_url, tab_texto = st.tabs(["🔗  Desde una URL", "✍️  Pegar reseñas"])
with tab_url:
    col_u, col_b = st.columns([5, 1], vertical_alignment="bottom")
    url = col_u.text_input("URL", placeholder="https://… (página con reseñas, o un CSV, JSON o TXT público)",
                           label_visibility="collapsed")
    if col_b.button("Analizar", type="primary", width="stretch", key="btn_url") and url.strip():
        try:
            with st.spinner("Descargando y buscando reseñas…"):
                res_url = resenas_desde_url(url)
            textos, origen = res_url.textos, url
            for a in res_url.avisos:
                st.info(a)
        except ErrorURL as e:
            st.warning(str(e))
        except (ValueError, OSError, UnicodeError, pd.errors.ParserError):
            st.error("No se ha podido leer esa URL.")
    st.caption("Funciona con páginas que marcan sus reseñas (schema.org) o con ficheros de datos. "
               "Si la página es de Amazon y la bloquea, pega las reseñas en la otra pestaña."
               if not url or not es_amazon(url) else
               "Amazon suele bloquear las descargas automáticas. Si pasa, copia las reseñas y pégalas en la otra pestaña.")
with tab_texto:
    entrada = st.text_area("Una reseña por línea", EJEMPLO, height=170)
    if st.button("Analizar", type="primary", key="btn_txt"):
        textos, origen = lista_de_resenas(entrada.splitlines()), "texto pegado"
        if not textos:
            st.warning("Escribe al menos una reseña.")

if textos:
    st.session_state["textos"] = textos
    st.session_state["origen"] = origen

# Si se cambia de modelo, las mismas reseñas se vuelven a clasificar con el nuevo.
textos = st.session_state.get("textos")
if not textos:
    st.stop()
if st.session_state.get("clasificado") != (elegido, textos):
    with st.spinner(f"Clasificando {len(textos)} reseñas con {NOMBRE.get(elegido, elegido)}…"):
        try:
            st.session_state["res"] = clasificar(elegido, textos)
        except (OSError, ImportError) as e:
            st.error(f"No se ha podido cargar {NOMBRE.get(elegido, elegido)}. La primera vez hay que descargarlo "
                     "de Hugging Face; mientras tanto puedes elegir TF-IDF en la barra lateral.")
            st.caption(str(e).splitlines()[0])
            st.stop()
    st.session_state["clasificado"] = (elegido, textos)
res = st.session_state["res"]
origen = st.session_state["origen"]
st.caption(f"Resultados de {NOMBRE.get(elegido, elegido)} · Origen: {origen}")

# ------------------------------------------------------------------ resultados
n = len(res)
conteos = {l: int((res["sentimiento"] == l).sum()) for l in LABELS}
st.markdown(f"""
<div class="kpis">
  <div class="kpi tot"><div class="v">{n}</div><div class="l">reseñas analizadas</div></div>
  <div class="kpi pos"><div class="v" style="color:{COLOR['Positivo']}">{conteos['Positivo'] / n:.0%}</div><div class="l">positivas ({conteos['Positivo']})</div></div>
  <div class="kpi neu"><div class="v" style="color:{COLOR['Neutro']}">{conteos['Neutro'] / n:.0%}</div><div class="l">neutras ({conteos['Neutro']})</div></div>
  <div class="kpi neg"><div class="v" style="color:{COLOR['Negativo']}">{conteos['Negativo'] / n:.0%}</div><div class="l">negativas ({conteos['Negativo']})</div></div>
</div>
""", unsafe_allow_html=True)

izq, der = st.columns([1.15, 1])
with izq:
    datos = pd.DataFrame({"sentimiento": LABELS, "reseñas": [conteos[l] for l in LABELS]})
    donut = (alt.Chart(datos).mark_arc(innerRadius=70, cornerRadius=4, padAngle=0.02)
             .encode(theta="reseñas:Q",
                     color=alt.Color("sentimiento:N", scale=alt.Scale(domain=LABELS, range=[COLOR[l] for l in LABELS]),
                                     legend=alt.Legend(orient="right", title=None, labelFontSize=13)),
                     tooltip=["sentimiento", "reseñas"])
             .properties(height=230))
    with st.container(border=True):
        st.markdown("**Reparto de sentimiento**")
        st.altair_chart(donut, width="stretch")
with der:
    pol = float(res["polaridad"].mean())
    dudosas = int((res["confianza"] < 0.5).sum())
    st.markdown(f"""
    <div class="card"><h3>Polaridad media</h3>
      <div class="big" style="color:{COLOR['Positivo'] if pol > .15 else COLOR['Negativo'] if pol < -.15 else COLOR['Neutro']}">{pol:+.2f}</div>
      <div class="pol"><span class="m" style="left:calc({(pol + 1) / 2 * 100:.1f}% - 2px)"></span></div>
      <div class="pol-l"><span>−1 muy negativa</span><span>0</span><span>+1 muy positiva</span></div>
      <p style="color:#5f6670;font-size:.85rem;margin:14px 0 0">Polaridad = P(positiva) − P(negativa).
      <b>{dudosas}</b> reseña{'s' if dudosas != 1 else ''} con confianza menor de 0,5: conviene revisarla{'s' if dudosas != 1 else ''} a mano.</p>
    </div>""", unsafe_allow_html=True)

st.markdown("#### Reseñas")
filtro = st.segmented_control("Filtrar", ["Todas"] + LABELS, default="Todas", label_visibility="collapsed")
orden = res.sort_values("confianza", ascending=False)
if filtro and filtro != "Todas":
    orden = orden[orden["sentimiento"] == filtro]
tarjetas = []
for _, f in orden.head(100).iterrows():
    s = f["sentimiento"]
    tarjetas.append(
        f'<div class="rev" style="--c:{COLOR[s]};--bg:{FONDO[s]}"><div class="top"><span class="tag">{s}</span>'
        f'<span class="bar"><i style="width:{f["confianza"] * 100:.0f}%"></i></span>'
        f'<span class="conf">{f["confianza"]:.0%} de confianza</span></div>'
        f'<div class="txt">{html.escape(f["texto"])}</div></div>')
st.markdown("".join(tarjetas) or "<p>No hay reseñas en esta categoría.</p>", unsafe_allow_html=True)
if len(orden) > 100:
    st.caption(f"Se muestran 100 de {len(orden)}. Descarga el CSV para verlas todas.")

st.download_button("⬇️ Descargar resultados (CSV)", res.to_csv(index=False).encode("utf-8"),
                   "sentimiento_resenas.csv", "text/csv")
