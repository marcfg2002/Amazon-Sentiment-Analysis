"""Tests de la lectura de reseñas desde una URL (sin red: se prueban los extractores)."""

import pytest

import fuentes_url
from fuentes_url import ErrorURL, comprobar_publica, desde_datos, desde_html, es_amazon, limpiar, pagina_bloqueada


def test_html_con_reviewbody():
    html = b"""<nav>menu</nav><div><span itemprop="reviewBody">Me encanta, funciona perfecto desde el primer dia.</span></div>
    <div><span itemprop="reviewBody">Se rompio enseguida<br>y no lo cambian.</span></div><p>Texto suelto de la pagina</p>"""
    textos, origen = desde_html(html)
    assert origen == "reseñas"
    assert textos == ["Me encanta, funciona perfecto desde el primer dia.", "Se rompio enseguida y no lo cambian."]


def test_html_sin_marcas_usa_parrafos():
    textos, origen = desde_html(b"<script>var x=1</script><p>Primer parrafo con bastante texto.</p><li>Un punto de lista largo.</li>")
    assert origen == "párrafos"
    assert "Primer parrafo con bastante texto." in textos and not any("var x" in t for t in textos)


def test_csv_elige_columna_de_texto():
    datos = b"id,estrellas,texto\n1,5,Muy buen producto lo recomiendo\n2,1,Horrible no funciona\n"
    assert desde_datos(datos, "text/csv", "https://x.com/r.csv") == ["Muy buen producto lo recomiendo", "Horrible no funciona"]


def test_json_lista_de_objetos():
    datos = b'{"reviews": [{"review_body": "Genial, llego a tiempo"}, {"review_body": "Regular"}]}'
    assert desde_datos(datos, "application/json", "https://x.com/r.json") == ["Genial, llego a tiempo", "Regular"]


def test_limpiar_quita_cortos_y_duplicados():
    assert limpiar(["ok", "Una reseña suficientemente larga", "una reseña  suficientemente larga"]) == ["Una reseña suficientemente larga"]


def test_amazon_bloqueado():
    assert es_amazon("https://www.amazon.es/dp/123") and not es_amazon("https://example.com")
    assert pagina_bloqueada(b"<html>Enter the characters you see below ... captcha</html>")


def test_cierre_suelto_no_corta_la_resena():
    html = '<div><div itemprop="reviewBody">Empieza bien </p>y sigue con más texto</div></div>'.encode()
    assert desde_html(html) == (["Empieza bien y sigue con más texto"], "reseñas")


def test_resena_anidada_sale_una_sola_vez():
    html = b'<div class="review-text"><span class="review-text-content">Me gusta mucho</span> Leer mas</div>'
    assert desde_html(html)[0] == ["Me gusta mucho Leer mas"]


def test_lista_sin_etiquetas_de_cierre():
    assert desde_html(b"<ul><li>Primera opinion<li>Segunda opinion</ul>")[0] == ["Primera opinion", "Segunda opinion"]


def test_atributos_sin_valor():
    assert desde_html(b"<div class itemprop><p>Un parrafo</p></div>")[0] == ["Un parrafo"]


def test_csv_de_excel_en_windows_1252():
    datos = "id;texto\n1;Está muy bien, dura un año\n2;Malo\n".encode("cp1252")
    assert desde_datos(datos, "text/csv", "https://x.com/r.csv")[0] == "Está muy bien, dura un año"


@pytest.mark.parametrize("datos, tipo", [(b"", "text/csv"), (b"{no es json", "application/json")])
def test_ficheros_rotos_dan_un_error_claro(datos, tipo):
    with pytest.raises(ErrorURL):
        desde_datos(datos, tipo, "https://x.com/r")


@pytest.mark.parametrize("url", ["http://localhost:8501", "http://127.0.0.1/", "http://169.254.169.254/latest",
                                 "http://10.0.0.5/", "http://[::1]/", "file:///etc/passwd", "ftp://example.com/x"])
def test_rechaza_direcciones_no_publicas(url):
    with pytest.raises(ErrorURL):
        comprobar_publica(url)


def test_rechaza_redirecciones_a_la_red_interna():
    with pytest.raises(ErrorURL):
        fuentes_url._RedireccionSegura().redirect_request(None, None, 302, "", {}, "http://127.0.0.1/")
