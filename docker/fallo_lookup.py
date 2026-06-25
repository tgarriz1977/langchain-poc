"""Lookup + ingest del corpus de jurisprudencia (RAG juris, ADR-005 Fase 1).
Módulo PURO (solo re/pathlib). Espeja articulo_lookup.py."""
from __future__ import annotations
import re
import logging
from pathlib import Path

log = logging.getLogger("fallo-lookup")

def _coerce(v: str):
    s = v.strip()
    if len(s) >= 2 and s[0] in "\"'" and s[-1] == s[0]:
        s = s[1:-1]
    low = s.lower()
    if low == "true":
        return True
    if low == "false":
        return False
    if re.fullmatch(r"-?\d+", s):     # freq_citado y otros numéricos -> int
        return int(s)
    return s

def parse_frontmatter(raw: str) -> tuple[dict, str]:
    """(metadata, body). Front-matter YAML PLANO `---\\nkey: value\\n---`. Sin front-matter -> ({}, raw).
    Valores: true/false -> bool, enteros -> int, comillas externas removidas. NO soporta valores multilínea
    (los .md del corpus usan holding de una sola línea); un valor multilínea quedaría truncado en la 1ª línea."""
    if not raw.startswith("---"):
        return {}, raw
    m = re.match(r"^---\s*\n(.*?)\n---\s*\n?(.*)$", raw, re.S)
    if not m:
        return {}, raw
    meta: dict = {}
    for line in m.group(1).splitlines():
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        kv = re.match(r"^([A-Za-z0-9_]+)\s*:\s*(.*)$", line)
        if kv:
            meta[kv.group(1)] = _coerce(kv.group(2))
    return meta, m.group(2)


# CSJN: T:P solo si hay contexto "Fallos"/"CSJN" o el string ES T:P puro (evita 'ley 75:12', '12:30 hs').
_RE_TP = re.compile(r"\b(\d{2,4})\s*:\s*(\d{1,4})\b")
_RE_TP_PURO = re.compile(r"^\s*(\d{2,4})\s*:\s*(\d{1,4})\s*$")
_RE_SCBA = re.compile(r"\b(Ac|Rc|Rp|A|B|C|I|L|P)\.?\s*(\d{1,3}(?:\.\d{3})+|\d{3,})\b", re.I)
_RE_CAUSA = re.compile(r"causa\s*n?[°ºo]?\.?\s*(\d{1,3}(?:\.\d{3})+|\d{3,})\b", re.I)

def canonicalizar_cita(raw: str) -> str | None:
    """Cita cruda -> clave canónica ('csjn:T:P' | 'scba:serie:digitos' | 'scba::digitos') o None.
    CSJN solo si hay 'Fallos'/'CSJN' o el string es T:P puro (no confunde 'ley 75:12')."""
    s = (raw or "").strip()
    pura = _RE_TP_PURO.match(s)
    if pura:
        return f"csjn:{int(pura.group(1))}:{int(pura.group(2))}"
    if re.search(r"\bfallos\b|\bc\.?s\.?j\.?n\b", s, re.I):
        m = _RE_TP.search(s)
        if m:
            return f"csjn:{int(m.group(1))}:{int(m.group(2))}"
    m = _RE_SCBA.search(s)
    if m:
        return f"scba:{m.group(1).lower()}:{re.sub(r'[^0-9]', '', m.group(2))}"
    m = _RE_CAUSA.search(s)
    if m:
        return f"scba::{re.sub(r'[^0-9]', '', m.group(1))}"
    return None


def _iter_fallos(inputs_dir: Path):
    for p in sorted(Path(inputs_dir).glob("*.md")):
        meta, body = parse_frontmatter(p.read_text(encoding="utf-8", errors="replace"))
        if meta.get("cita_canonica"):
            yield p, meta, body

def build_index(inputs_dir: Path) -> dict[str, Path]:
    """glob *.md con front-matter -> {clave_canonica: path}. Keep-first ante colisión (ver find_cita_collisions)."""
    idx: dict[str, Path] = {}
    for p, meta, _ in _iter_fallos(inputs_dir):
        key = canonicalizar_cita(meta["cita_canonica"])
        if key:
            if key in idx and idx[key] != p:
                log.warning("Colisión de clave de cita %s: %s vs %s (se conserva el primero)", key, idx[key].name, p.name)
            idx.setdefault(key, p)
    return idx

def find_cita_collisions(inputs_dir: Path) -> dict[str, list[str]]:
    """{clave: [archivos]} para claves con >1 archivo (citas que colapsan). Vacío = corpus limpio."""
    acc: dict[str, list[str]] = {}
    for p, meta, _ in _iter_fallos(inputs_dir):
        key = canonicalizar_cita(meta["cita_canonica"])
        if key:
            acc.setdefault(key, []).append(p.name)
    return {k: v for k, v in acc.items() if len(v) > 1}

def load_fallo(path: Path) -> dict:
    meta, body = parse_frontmatter(Path(path).read_text(encoding="utf-8"))
    return {
        "cita_canonica": meta.get("cita_canonica", ""),
        "tribunal": meta.get("tribunal"),
        "caratula": meta.get("caratula", ""),
        "fecha_fallo": meta.get("fecha_fallo"),
        "regimen_aplicable": meta.get("regimen_aplicable"),
        "instancia": meta.get("instancia"),
        "fuente_doctrina": meta.get("fuente_doctrina"),
        "holding_verificado_contra_fuente": bool(meta.get("holding_verificado_contra_fuente", False)),
        "fuente_url": meta.get("fuente_url", ""),
        "holding": meta.get("holding", ""),
        "texto": body.strip(),
        "source": Path(path).name,
    }

def resolve(raw_cita: str, inputs_dir: Path) -> dict | None:
    key = canonicalizar_cita(raw_cita)
    if not key:
        return None
    idx = build_index(inputs_dir)
    path = idx.get(key)
    if path is None and key.startswith("scba::"):   # letterless -> fallback por dígitos
        dig = key.split(":")[-1]
        matches = [v for k, v in idx.items() if k.startswith("scba:") and k.endswith(":" + dig)]
        path = matches[0] if len(matches) >= 1 else None
    return load_fallo(path) if path is not None else None


_META_KEYS = (
    "cita_canonica", "tribunal", "caratula", "fecha_fallo", "regimen_aplicable", "instancia",
    "fuente_doctrina", "holding_verificado_contra_fuente", "fuente_url", "freq_citado",
)
# corta la sección editorial "## Nota de curado" (con o sin la regla horizontal '---' que la precede)
_RE_NOTA_CURADO = re.compile(r"\n+(?:---\s*\n+)?##\s*Nota de curado.*$", re.S)

def build_fallo_chunks(raw: str, source: str) -> tuple[list[str], list[dict]]:
    """De un .md de fallo arma (texts, metadatas). Chunk 0 = holding privilegiado (is_holding=True) si hay
    holding; luego el cuerpo (sin la 'Nota de curado' editorial). TODA la metadata del front-matter en CADA chunk.
    El splitting fino del cuerpo lo hace RecursiveCharacterTextSplitter en server.index_documents."""
    meta_fm, body = parse_frontmatter(raw)
    base = {k: meta_fm[k] for k in _META_KEYS if k in meta_fm}
    base["source"] = source
    base["holding_verificado_contra_fuente"] = bool(meta_fm.get("holding_verificado_contra_fuente", False))
    texts: list[str] = []
    metas: list[dict] = []
    holding = (meta_fm.get("holding") or "").strip()
    if holding:
        texts.append(f"[HOLDING] {meta_fm.get('cita_canonica','')} — {meta_fm.get('caratula','')}\n{holding}")
        metas.append({**base, "is_holding": True})
    cuerpo = _RE_NOTA_CURADO.sub("", body).strip()
    if cuerpo:
        texts.append(cuerpo)
        metas.append({**base, "is_holding": False})
    return texts, metas


def assert_expected_collection(collection: str, expected: str | None) -> None:
    """Levanta ValueError si la instancia declara una colección esperada y QDRANT_COLLECTION no coincide
    (= mal configurada -> un /reindex borraría una colección ajena). Sin 'expected' (None/'') no hay guard,
    así CF/apremios -que comparten imagen y no la setean- siguen reindexando su propia colección sin cambios."""
    if expected and collection != expected:
        raise ValueError(
            f"QDRANT_COLLECTION='{collection}' != EXPECTED_COLLECTION='{expected}': "
            f"un /reindex borraría una colección que no es la de esta instancia. Abortado."
        )
