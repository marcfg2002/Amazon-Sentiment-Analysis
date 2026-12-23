"""Prueba la app de principio a fin con el modelo TF-IDF, que no necesita descargar nada."""
from pathlib import Path

from streamlit.testing.v1 import AppTest

from run_experiments import modelo_base

APP = str(Path(__file__).resolve().parent.parent / "app.py")


def _analizar(texto: str) -> AppTest:
    app = AppTest.from_file(APP, default_timeout=60).run()
    app.selectbox[0].set_value("tfidf_logreg").run()
    app.text_area[0].set_value(texto)
    return next(b for b in app.button if b.key == "btn_txt").click().run()


def test_clasifica_resenas_pegadas():
    app = _analizar("Una estafa, se rompió el primer día y no lo recomiendo\nPerfecto, funciona genial, muy contento")
    assert not app.exception
    pagina = " ".join(m.value for m in app.markdown)
    assert '<span class="tag">Negativo</span>' in pagina and '<span class="tag">Positivo</span>' in pagina


def test_avisa_si_no_hay_texto():
    app = _analizar("   \n  ")
    assert not app.exception
    assert any("al menos una reseña" in w.value for w in app.warning)


def test_modelo_base():
    assert modelo_base("beto_ft2") == "beto"
    assert modelo_base("distilbert_es") == "distilbert_es"
