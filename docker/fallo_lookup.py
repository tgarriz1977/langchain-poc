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
