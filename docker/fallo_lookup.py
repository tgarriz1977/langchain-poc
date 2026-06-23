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
