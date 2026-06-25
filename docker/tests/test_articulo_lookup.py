import pytest
from pathlib import Path

FIXTURES = Path(__file__).parent / "fixtures" / "inputs"


def test_fixtures_presentes():
    nombres = sorted(p.name for p in FIXTURES.glob("art-*.md"))
    assert nombres == [
        "art-0104.md", "art-0157.md", "art-0177.md", "art-0179.md",
        "art-0184-bis.md", "art-0184-quinques.md", "art-0206.md",
        "art-0227-octies.md", "art-0227-quinquies.md",
    ]


from articulo_lookup import canonicalizar_numero


@pytest.mark.parametrize("entrada,esperado", [
    ("157", "157"),
    ("art. 157", "157"),
    ("ARTÍCULO 157", "157"),
    ("  157  ", "157"),
    ("184 bis", "184-bis"),
    ("184bis", "184-bis"),
    ("184-bis", "184-bis"),
    ("184 quinques", "184-quinquies"),   # grafía de la fuente -> canónica
    ("184 quinqués", "184-quinquies"),   # grafía acentuada (como en el header)
    ("184 quinquies", "184-quinquies"),  # grafía correcta del usuario
    ("157.", "157"),                     # puntuación final -> sin punto
    ("0157", "157"),                     # ceros a la izquierda -> sin ceros
    ("art. 157.", "157"),                # prefijo art + puntuación final
    ("184 bis.", "184-bis"),             # sufijo + puntuación final
])
def test_canonicalizar_numero(entrada, esperado):
    assert canonicalizar_numero(entrada) == esperado


from articulo_lookup import build_index

def test_build_index_mapea_y_absorbe_grafia():
    idx = build_index(FIXTURES)
    assert set(idx) == {"104", "157", "177", "179", "184-bis", "184-quinquies", "206", "227-octies", "227-quinquies"}
    # el archivo 'quinques' queda accesible por la grafía canónica 'quinquies'
    assert idx["184-quinquies"].name == "art-0184-quinques.md"


from articulo_lookup import formatear_cita

@pytest.mark.parametrize("canon,cita", [
    ("157", "art. 157 CF"),
    ("184-bis", "art. 184 bis CF"),
    ("184-quinquies", "art. 184 quinquies CF"),
])
def test_formatear_cita(canon, cita):
    assert formatear_cita(canon) == cita


from articulo_lookup import parse_header

def test_parse_header_sin_capitulo():
    h = "### ARTÍCULO 157. — LIBRO PRIMERO - PARTE GENERAL · TÍTULO XIV"
    assert parse_header(h) == {
        "libro": "LIBRO PRIMERO - PARTE GENERAL", "titulo": "TÍTULO XIV", "capitulo": None,
    }

def test_parse_header_con_capitulo_y_cola_modificatoria():
    h = "### ARTÍCULO 184 bis. — LIBRO SEGUNDO - PARTE ESPECIAL · TÍTULO II · CAPÍTULO I (Texto según Ley 15558)"
    assert parse_header(h) == {
        "libro": "LIBRO SEGUNDO - PARTE ESPECIAL", "titulo": "TÍTULO II", "capitulo": "CAPÍTULO I",
    }

def test_parse_header_sin_separador_fallback_gracil():
    # Sin em/en-dash el header no es parseable -> fallback grácil (todo None), no excepción.
    assert parse_header("### no dash here") == {
        "libro": None, "titulo": None, "capitulo": None,
    }


from articulo_lookup import extraer_marcadores

def test_marcadores_art157_un_parrafo():
    texto = (FIXTURES / "art-0157.md").read_text(encoding="utf-8")
    assert extraer_marcadores(texto) == (["Párrafo sustituido por Ley 14333"], False)

def test_marcadores_art104_multiples_dedup_y_recencia():
    texto = (FIXTURES / "art-0104.md").read_text(encoding="utf-8")
    segun, derogado = extraer_marcadores(texto)
    assert segun == [
        "Texto según Ley 14394",                         # header + cuerpo -> dedup a 1
        "Incorporado como segundo párrafo por Ley 14553",
        "Párrafo según Ley 15558",                       # más reciente: NO se dropea
    ]
    assert derogado is False

def test_marcadores_art179_derogado_completo():
    texto = (FIXTURES / "art-0179.md").read_text(encoding="utf-8")
    segun, derogado = extraer_marcadores(texto)
    assert derogado is True       # "(Artículo DEROGADO por Ley 14357)" = artículo completo
    assert segun == []            # el marcador DEROGADO no es texto_segun

def test_marcadores_art206_derogado_sin_por_segun():
    # "(DEROGADO POR ART. 110 DE LA LEY 15079)": RE_MARCADOR NO lo toma (LEY no va tras por/según),
    # pero es derogado-COMPLETO → derogado=True por RE_DEROGADO_COMPLETO.
    texto = (FIXTURES / "art-0206.md").read_text(encoding="utf-8")
    _, derogado = extraer_marcadores(texto)
    assert derogado is True

def test_marcadores_art177_parcial_sigue_vigente():
    # art-0177: tiene incisos derogados pero el ARTÍCULO está VIGENTE → derogado=False, con texto_segun activos.
    texto = (FIXTURES / "art-0177.md").read_text(encoding="utf-8")
    segun, derogado = extraer_marcadores(texto)
    assert derogado is False
    assert len(segun) >= 1


from articulo_lookup import resolve

def test_resolve_157_completo():
    art = resolve("157", FIXTURES)
    assert art["articulo"] == "art. 157 CF"
    assert art["libro"] == "LIBRO PRIMERO - PARTE GENERAL"
    assert art["titulo"] == "TÍTULO XIV"
    assert art["capitulo"] is None
    assert art["texto"].startswith("(Párrafo sustituido por Ley 14333)")  # NBSP (U+00A0) tras ')' en el cuerpo
    assert art["texto_segun"] == ["Párrafo sustituido por Ley 14333"]
    assert art["derogado"] is False
    assert art["source"] == "art-0157.md"

def test_resolve_alias_grafia():
    art = resolve("184 quinquies", FIXTURES)   # grafía correcta del usuario
    assert art["source"] == "art-0184-quinques.md"
    assert art["articulo"] == "art. 184 quinquies CF"

def test_resolve_ordinal_alto():
    assert resolve("227 octies", FIXTURES)["source"] == "art-0227-octies.md"

def test_resolve_derogado():
    assert resolve("179", FIXTURES)["derogado"] is True

def test_resolve_inexistente():
    assert resolve("9999", FIXTURES) is None


from articulo_lookup import es_articulo_derogado


def test_es_articulo_derogado_completo():
    # art-206 "(DEROGADO POR ART. 110 DE LA LEY 15079)" y art-179 "(Artículo DEROGADO por Ley 14357)" → enteros.
    assert es_articulo_derogado("206", FIXTURES) is True
    assert es_articulo_derogado("179", FIXTURES) is True

def test_es_articulo_derogado_vigente_y_parcial():
    assert es_articulo_derogado("157", FIXTURES) is False   # vigente
    assert es_articulo_derogado("177", FIXTURES) is False   # inciso derogado, artículo VIGENTE
    assert es_articulo_derogado(None, FIXTURES) is False     # chunk sin metadata 'articulo'

def test_es_articulo_derogado_memoiza_por_clave_canonica():
    cache: dict[str, bool] = {}
    assert es_articulo_derogado("art. 206.", FIXTURES, cache) is True   # grafía cruda → clave canónica
    assert cache == {"206": True}                                        # quedó cacheado
    assert es_articulo_derogado("206", FIXTURES, cache) is True          # 2da llamada usa el cache
