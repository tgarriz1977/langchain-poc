"""Lookup exacto de artículos del Código Fiscal (Fase 2, ADR-004).

Módulo puro (solo re + pathlib): resuelve un nº de artículo a su texto vigente +
metadata, leyendo los archivos fuente `art-NNNN.md` (sin embedding, sin Qdrant).
Espeja la convención de rag-evaluation/corpus/cf_pba/parsear.py (libro incluye la parte).
"""
from __future__ import annotations

import re
from pathlib import Path

# Alias de grafía: la fuente escribe "quinques"/"quinqués" en el art-184 (typo, sin 'i').
ORDINAL_ALIAS = {"quinques": "quinquies", "quinqués": "quinquies"}


def canonicalizar_numero(raw: str) -> str:
    """'157'->'157'; '184 bis'|'184bis'|'184-bis'->'184-bis'; 'quinques'/'quinqués'/'quinquies'->'184-quinquies'."""
    s = raw.strip().lower()
    s = re.sub(r"^art(?:[íi]culos?|s?)\.?\s*", "", s)   # quita 'art.'/'art'/'artículo'
    s = re.sub(r"(?<=\d)(?=[a-z])", "-", s)              # 184bis -> 184-bis (límite dígito->letra)
    s = re.sub(r"[\s_]+", "-", s)                        # espacios/_ -> guion
    s = re.sub(r"-+", "-", s).strip("-")
    partes = [ORDINAL_ALIAS.get(p, p) for p in s.split("-")]
    return "-".join(partes)
