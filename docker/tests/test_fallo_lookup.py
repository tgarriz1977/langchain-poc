# docker/tests/test_fallo_lookup.py
import tempfile
from pathlib import Path

import pytest

from fallo_lookup import (
    assert_expected_collection,
    build_fallo_chunks,
    build_index,
    canonicalizar_cita,
    find_cita_collisions,
    parse_frontmatter,
    resolve,
)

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


@pytest.mark.parametrize("raw,esperado", [
    ("Fallos 326:3899", "csjn:326:3899"),
    ("Fallos: 326:3899", "csjn:326:3899"),
    ("326:3899", "csjn:326:3899"),               # solo T:P
    ("CSJN Fallos 342:1903", "csjn:342:1903"),
    ("A. 71.078", "scba:a:71078"),
    ("Ac. 90.299", "scba:ac:90299"),
    ("Ac 90299", "scba:ac:90299"),
    ("C. 121.754", "scba:c:121754"),
    ("L. 89.667", "scba:l:89667"),
    ("causa 121754", "scba::121754"),            # letterless -> serie vacía
])
def test_canonicalizar_cita(raw, esperado):
    assert canonicalizar_cita(raw) == esperado

def test_series_distintas_no_colapsan():
    assert canonicalizar_cita("A. 12.345") != canonicalizar_cita("Ac. 12.345")

@pytest.mark.parametrize("garble", ["A.73.85x", "Ac. 9O.299", "Fallos 326:38g9", "no es una cita"])
def test_garbles_y_no_citas_devuelven_none(garble):
    assert canonicalizar_cita(garble) is None

@pytest.mark.parametrize("falso_positivo", ["ley 75:12", "12:30 hs", "art. 2532"])
def test_no_confunde_texto_libre_con_cita_csjn(falso_positivo):
    assert canonicalizar_cita(falso_positivo) is None


@pytest.mark.parametrize("raw,esperado", [
    ("ver Fallos 320:619 y 326:3899", "csjn:320:619"),               # primer T:P gana
    ("SCBA, Fallos 326:3899 (citado en Ac. 90.299)", "csjn:326:3899"),  # T:P > SCBA con contexto Fallos
])
def test_precedencia_csjn_primer_tp_gana(raw, esperado):
    assert canonicalizar_cita(raw) == esperado


def test_build_index_mapea_cita_a_archivo():
    idx = build_index(FIX)
    assert "csjn:326:3899" in idx
    assert "scba:ac:90299" in idx

def test_find_cita_collisions_detecta_misma_clave():
    # colision-a.md (A. 12.345) y colision-b.md (Ac. 12.345) son series distintas -> NO colisionan
    assert find_cita_collisions(FIX) == {}
    # pero dos archivos con la MISMA cita sí: lo probamos sintéticamente
    d = Path(tempfile.mkdtemp())
    for n in ("x.md", "y.md"):
        (d / n).write_text('---\ncita_canonica: "A. 12.345"\n---\nc', encoding="utf-8")
    col = find_cita_collisions(d)
    assert "scba:a:12345" in col and len(col["scba:a:12345"]) == 2

def test_build_index_keep_first_ante_colision():
    # dos archivos con la MISMA cita -> build_index conserva UNA sola entrada (keep-first),
    # complementando a find_cita_collisions que reporta el conflicto.
    d = Path(tempfile.mkdtemp())
    for n in ("x.md", "y.md"):
        (d / n).write_text('---\ncita_canonica: "A. 12.345"\n---\nc', encoding="utf-8")
    idx = build_index(d)
    claves_a_12345 = [k for k in idx if k == "scba:a:12345"]
    assert len(claves_a_12345) == 1
    assert idx["scba:a:12345"].name == "x.md"   # sorted glob -> el primero gana

def test_resolve_full_text_con_instancia():
    f = resolve("Fallos 326:3899", FIX)
    assert f is not None
    assert f["cita_canonica"] == "Fallos 326:3899"
    assert f["instancia"] == "CSJN"
    assert "Filcrosa" in f["caratula"]
    assert f["holding_verificado_contra_fuente"] is True
    assert len(f["texto"]) > 200

def test_resolve_variantes_y_letterless():
    assert resolve("326:3899", FIX)["cita_canonica"] == "Fallos 326:3899"
    assert resolve("Ac 90299", FIX)["cita_canonica"] == "Ac. 90.299"
    # letterless: "causa 90299" cae al fallback de dígitos y resuelve al único scba:*:90299
    assert resolve("causa 90299", FIX)["cita_canonica"] == "Ac. 90.299"

def test_resolve_inexistente_y_garble_none():
    assert resolve("Fallos 999:999", FIX) is None
    assert resolve("A.73.85x", FIX) is None


def test_build_fallo_chunks_holding_chunk0_y_metadata():
    raw = FIX.joinpath("csjn-326-3899.md").read_text(encoding="utf-8")
    texts, metas = build_fallo_chunks(raw, "csjn-326-3899.md")
    assert texts[0].startswith("[HOLDING]")        # chunk 0 = holding (sin escape-hatch)
    assert metas[0]["is_holding"] is True
    for mta in metas:
        assert mta["cita_canonica"] == "Fallos 326:3899"
        assert mta["tribunal"] == "CSJN"
        assert mta["instancia"] == "CSJN"
        assert mta["source"] == "csjn-326-3899.md"
        assert mta["holding_verificado_contra_fuente"] is True
        assert mta["freq_citado"] == 12            # int propagado
    assert len(texts) >= 2 and len(texts) == len(metas)
    # la "Nota de curado" (editorial) NO se indexa como cuerpo del fallo
    cuerpo = texts[-1]
    assert "Nota de curado" not in cuerpo

def test_build_fallo_chunks_holding_sin_cuerpo_un_solo_chunk():
    raw = '---\ncita_canonica: "X 1"\ntribunal: SCBA\nholding: "H"\n---\n'
    texts, metas = build_fallo_chunks(raw, "x.md")
    assert len(texts) == 1 and metas[0]["is_holding"] is True

def test_build_fallo_chunks_cuerpo_sin_holding():
    raw = '---\ncita_canonica: "X 1"\ntribunal: SCBA\n---\nCuerpo.'
    texts, metas = build_fallo_chunks(raw, "x.md")
    assert all(m.get("is_holding", False) is False for m in metas)
    assert texts[0].strip() == "Cuerpo."


def test_guard_unset_no_bloquea_nada():   # CF/apremios (sin EXPECTED_COLLECTION) no se ven afectados
    assert_expected_collection("langchain-cf", expected=None) is None
    assert_expected_collection("langchain-poc", expected="") is None

def test_guard_bloquea_mismatch_y_permite_match():
    assert_expected_collection("langchain-juris", expected="langchain-juris") is None
    with pytest.raises(ValueError):
        assert_expected_collection("langchain-cf", expected="langchain-juris")   # juris mal config -> wipe de CF
