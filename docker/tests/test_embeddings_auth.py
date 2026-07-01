"""VLLMEmbeddings manda `Authorization: Bearer <EMBED_API_KEY>` cuando la key está
seteada (p.ej. EMBED_API_BASE apuntando a litellm/apillm), y NO manda header cuando
está vacía (compat con el vLLM de embeddings in-cluster, que no exige auth).

`import server` corre INPUTS_DIR.mkdir() a nivel módulo -> DATA_DIR debe existir antes.
"""
import os
import tempfile

os.environ.setdefault("DATA_DIR", tempfile.mkdtemp())

import server  # noqa: E402 — after env setup


def _capture_httpx_post(monkeypatch):
    calls = []

    def fake_post(url, **kwargs):
        calls.append((url, kwargs))

        class _Resp:
            def raise_for_status(self):
                pass

            def json(self):
                return {"data": [{"embedding": [0.1, 0.2, 0.3]}]}

        return _Resp()

    monkeypatch.setattr(server.httpx, "post", fake_post)
    return calls


def test_embeddings_manda_bearer_cuando_hay_key(monkeypatch):
    calls = _capture_httpx_post(monkeypatch)
    monkeypatch.setattr(server, "EMBED_API_KEY", "sk-test-123")
    monkeypatch.setattr(server, "embeddings", None)  # bust el memo lazy
    server.get_embeddings().embed_query("prescripción")
    _url, kwargs = calls[-1]
    assert kwargs.get("headers", {}).get("Authorization") == "Bearer sk-test-123"


def test_embeddings_sin_key_no_manda_auth(monkeypatch):
    calls = _capture_httpx_post(monkeypatch)
    monkeypatch.setattr(server, "EMBED_API_KEY", "")
    monkeypatch.setattr(server, "embeddings", None)
    server.get_embeddings().embed_query("prescripción")
    url, kwargs = calls[-1]
    assert "Authorization" not in kwargs.get("headers", {})
    assert url.endswith("/v1/embeddings")  # base + /v1/embeddings
