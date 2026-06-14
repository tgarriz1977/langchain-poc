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
