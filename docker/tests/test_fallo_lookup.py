# docker/tests/test_fallo_lookup.py
from pathlib import Path
from fallo_lookup import parse_frontmatter

FIX = Path(__file__).parent / "fixtures" / "juris"

def test_parse_frontmatter_extrae_meta_y_body():
    raw = FIX.joinpath("csjn-326-3899.md").read_text(encoding="utf-8")
    meta, body = parse_frontmatter(raw)
    assert meta["cita_canonica"] == "Fallos 326:3899"
    assert meta["tribunal"] == "CSJN"
    assert meta["instancia"] == "CSJN"
    assert meta["holding_verificado_contra_fuente"] is True   # bool, no str
    assert meta["freq_citado"] == 12                          # int, no "12"
    assert meta["regimen_aplicable"].startswith("CCyC-sensible")
    # invariante correcta: el FRONT-MATTER no quedó en el body (el body SÍ puede tener '---' como regla horizontal)
    assert not body.lstrip().startswith("---")
    assert "cita_canonica:" not in body
    assert len(body.strip()) > 0

def test_parse_frontmatter_sin_frontmatter_devuelve_meta_vacia():
    # archivo estilo CF (sin front-matter) -> ({}, raw)
    raw = FIX.joinpath("art-9999.md").read_text(encoding="utf-8")
    meta, body = parse_frontmatter(raw)
    assert meta == {}
    assert body.startswith("### ARTÍCULO 9999")
