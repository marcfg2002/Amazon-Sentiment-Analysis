"""Tests de la lectura de reseñas desde una URL (sin red: se prueban los extractores)."""

from fuentes_url import desde_datos, desde_html, es_amazon, limpiar, pagina_bloqueada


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
