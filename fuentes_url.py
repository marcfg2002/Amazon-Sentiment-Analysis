"""Leer reseñas a partir de una URL.

Acepta tres tipos de enlace:
- Un fichero de datos público (CSV, TSV, JSON o TXT): cada fila o línea es una reseña.
- Una página web: se buscan los bloques marcados como reseña (schema.org `reviewBody`
  o los atributos que usan las tiendas); si no hay, se usan los párrafos con texto.
- Una página de Amazon solo funciona si la página llega completa. Amazon suele responder
  con una comprobación anti-bots a las descargas automáticas; en ese caso se avisa al usuario
  y no se intenta saltar la comprobación.
"""
from __future__ import annotations

import io
import json
import re
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from html.parser import HTMLParser
from urllib.parse import urlparse

import pandas as pd

USER_AGENT = "AmazonSentimentAnalysis/1.0 (proyecto academico; +https://github.com/marcfg2002/Amazon-Sentiment-Analysis)"
TIMEOUT_S = 15
MAX_BYTES = 5_000_000
MAX_RESENAS = 300
MIN_CHARS, MAX_CHARS = 20, 2000


class ErrorURL(Exception):
    """Error con un mensaje pensado para enseñarlo tal cual al usuario."""


@dataclass
class Resultado:
    textos: list[str]
    origen: str                     # "datos", "reseñas" o "párrafos"
    avisos: list[str] = field(default_factory=list)


# ------------------------------------------------------------------ descarga
def descargar(url: str) -> tuple[bytes, str]:
    url = url.strip()
    if not re.match(r"^https?://", url, re.IGNORECASE):
        url = "https://" + url
    if not urlparse(url).netloc:
        raise ErrorURL("La URL no es válida.")
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, "Accept-Language": "es-ES,es;q=0.9"})
    try:
        with urllib.request.urlopen(req, timeout=TIMEOUT_S) as r:
            datos = r.read(MAX_BYTES + 1)
            tipo = r.headers.get("Content-Type", "")
            estado = r.status
    except urllib.error.HTTPError as e:
        raise ErrorURL(f"La página respondió con un error {e.code}.") from e
    except (urllib.error.URLError, TimeoutError) as e:
        raise ErrorURL("No se ha podido abrir la URL. Comprueba que es pública y que está bien escrita.") from e
    if len(datos) > MAX_BYTES:
        raise ErrorURL("El fichero pesa más de 5 MB.")
    if estado == 202 or (es_amazon(url) and pagina_bloqueada(datos)):
        raise ErrorURL(
            "Amazon no deja descargar esta página de forma automática (pide una comprobación anti-bots). "
            "Abre las reseñas en el navegador, cópialas y pégalas en la pestaña «Pegar reseñas»."
        )
    return datos, tipo.lower()


def es_amazon(url: str) -> bool:
    return "amazon." in urlparse(url if "://" in url else "https://" + url).netloc.lower()


def pagina_bloqueada(datos: bytes) -> bool:
    t = datos[:200_000].decode("utf-8", "ignore").lower()
    return "captcha" in t or "validatecaptcha" in t or "robot check" in t


# ------------------------------------------------------------------ ficheros de datos
def _columna_texto(df: pd.DataFrame) -> str:
    preferidas = ["review_body", "reviewbody", "review", "reseña", "resena", "texto", "text", "comentario", "opinion", "body"]
    por_nombre = {c.lower().strip(): c for c in df.columns}
    for p in preferidas:
        if p in por_nombre:
            return por_nombre[p]
    texto = df.select_dtypes(include="object")
    if texto.empty:
        raise ErrorURL("El fichero no tiene ninguna columna de texto.")
    return texto.apply(lambda s: s.astype(str).str.len().mean()).idxmax()


def desde_datos(datos: bytes, tipo: str, url: str) -> list[str] | None:
    ruta = urlparse(url).path.lower()
    texto = datos.decode("utf-8-sig", "replace")
    if ruta.endswith((".csv", ".tsv")) or "text/csv" in tipo:
        df = pd.read_csv(io.StringIO(texto), sep=None, engine="python")
        return df[_columna_texto(df)].dropna().astype(str).tolist()
    if ruta.endswith(".json") or "application/json" in tipo:
        obj = json.loads(texto)
        if isinstance(obj, dict):
            obj = next((v for v in obj.values() if isinstance(v, list)), [obj])
        if obj and isinstance(obj[0], dict):
            df = pd.DataFrame(obj)
            return df[_columna_texto(df)].dropna().astype(str).tolist()
        return [str(x) for x in obj]
    if ruta.endswith(".txt") or tipo.startswith("text/plain"):
        return [l for l in texto.splitlines() if l.strip()]
    return None


# ------------------------------------------------------------------ páginas web
class _Extractor(HTMLParser):
    """Recoge el texto de los bloques de reseña y, aparte, el de los párrafos."""

    BLOQUES = frozenset({"p", "li", "blockquote", "div", "span", "section", "article"})
    IGNORAR = frozenset({"script", "style", "noscript", "nav", "header", "footer", "form", "svg", "button"})

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.resenas: list[str] = []
        self.parrafos: list[str] = []
        self._pila: list[tuple[str, bool, list[str]]] = []
        self._ignorar = 0

    @staticmethod
    def _es_resena(attrs: dict) -> bool:
        if attrs.get("itemprop", "").lower() == "reviewbody":
            return True
        if attrs.get("data-hook", "") in ("review-body", "review-collapsed"):
            return True
        clase = attrs.get("class", "").lower()
        return bool(re.search(r"(review|reseña|opinion|comment)[-_ ]?(body|text|content|texto)", clase))

    def handle_starttag(self, tag, attrs):
        if tag in self.IGNORAR:
            self._ignorar += 1
            return
        if tag in self.BLOQUES or tag == "br":
            if tag == "br":
                if self._pila:
                    self._pila[-1][2].append(" ")
                return
            self._pila.append((tag, self._es_resena(dict(attrs)), []))

    def handle_endtag(self, tag):
        if tag in self.IGNORAR:
            self._ignorar = max(0, self._ignorar - 1)
            return
        if not self._pila or tag not in self.BLOQUES:
            return
        # cierra hasta la etiqueta correspondiente
        while self._pila:
            t, es_resena, trozos = self._pila.pop()
            texto = " ".join("".join(trozos).split())
            if self._pila:
                self._pila[-1][2].append(" " + texto + " ")
            if es_resena:
                self.resenas.append(texto)
            elif t in ("p", "li", "blockquote"):
                self.parrafos.append(texto)
            if t == tag:
                break

    def handle_data(self, data):
        if self._ignorar or not self._pila:
            return
        self._pila[-1][2].append(data)


def desde_html(datos: bytes) -> tuple[list[str], str]:
    ex = _Extractor()
    ex.feed(datos.decode("utf-8", "replace"))
    ex.close()
    if ex.resenas:
        return ex.resenas, "reseñas"
    return ex.parrafos, "párrafos"


# ------------------------------------------------------------------ entrada principal
def limpiar(textos: list[str]) -> list[str]:
    vistos, salida = set(), []
    for t in textos:
        t = " ".join(str(t).split())
        if MIN_CHARS <= len(t) <= MAX_CHARS and t.lower() not in vistos:
            vistos.add(t.lower())
            salida.append(t)
    return salida


def resenas_desde_url(url: str) -> Resultado:
    datos, tipo = descargar(url)
    avisos = []
    textos = desde_datos(datos, tipo, url)
    origen = "datos"
    if textos is None:
        textos, origen = desde_html(datos)
        if origen == "párrafos":
            avisos.append("La página no marca qué es una reseña, así que se analizan sus párrafos de texto.")
    textos = limpiar(textos)
    if not textos:
        raise ErrorURL("No se ha encontrado texto para analizar en esa URL.")
    if len(textos) > MAX_RESENAS:
        avisos.append(f"Hay {len(textos)} textos; se analizan los {MAX_RESENAS} primeros.")
        textos = textos[:MAX_RESENAS]
    return Resultado(textos, origen, avisos)
