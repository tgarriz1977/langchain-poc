"""Wiring test for server.py juris integration (Task 7).

`import server` runs module-level INPUTS_DIR.mkdir() which needs DATA_DIR to exist.
We set DATA_DIR to a tmp dir via env before the import so it doesn't require /app.
"""
import os
import tempfile
from pathlib import Path

# Must be set BEFORE importing server so INPUTS_DIR.mkdir() succeeds.
_TMP_DATA = tempfile.mkdtemp()
os.environ["DATA_DIR"] = _TMP_DATA

import server  # noqa: E402 — after env setup

from fastapi.testclient import TestClient  # noqa: E402
from fallo_lookup import parse_frontmatter, assert_expected_collection  # noqa: E402

FIX = Path(__file__).parent / "fixtures" / "juris"


def test_fallo_endpoint_registrado_y_responde(monkeypatch):
    monkeypatch.setattr(server, "INPUTS_DIR", FIX)
    assert any(getattr(r, "path", "") == "/fallo/{cita:path}" for r in server.app.routes)
    c = TestClient(server.app)
    ok = c.get("/fallo/Fallos 326:3899")          # FalloResponse(**load_fallo(...)) debe validar
    assert ok.status_code == 200
    assert ok.json()["cita_canonica"] == "Fallos 326:3899"
    assert ok.json()["instancia"] == "CSJN"
    assert c.get("/fallo/Fallos 999:999").status_code == 404


def test_cf_sin_frontmatter_cae_al_branch_cf():
    # art-9999.md (estilo CF, sin front-matter) NO debe tratarse como fallo:
    # parse_frontmatter devuelve meta vacía => index_documents lo manda al branch CF.
    raw = FIX.joinpath("art-9999.md").read_text(encoding="utf-8")
    meta, _ = parse_frontmatter(raw)
    assert meta == {}
    assert not meta.get("cita_canonica")


def test_guard_noop_con_expected_collection_unset():
    # Unset (None) => sin guard => CF/apremios reindexan su propia colección sin cambios.
    assert assert_expected_collection("cualquiera", None) is None


def test_reindex_guard_mismatch_devuelve_409(monkeypatch):
    # EXPECTED_COLLECTION != QDRANT_COLL => el guard levanta ValueError ANTES de tocar Qdrant
    # => /reindex debe devolver 409 limpio (no 500). No requiere Qdrant.
    monkeypatch.setattr(server, "EXPECTED_COLLECTION", "langchain-juris")
    monkeypatch.setattr(server, "QDRANT_COLL", "langchain-cf")
    c = TestClient(server.app)
    r = c.post("/reindex")
    assert r.status_code == 409
    assert "EXPECTED_COLLECTION" in r.json()["detail"]
