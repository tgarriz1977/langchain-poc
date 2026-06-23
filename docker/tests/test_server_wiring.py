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
