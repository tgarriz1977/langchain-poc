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


# art-0157.md -> "157"; art-0184-bis.md -> "184-bis"; art-0184-quinques.md -> "184-quinques"
RE_ARTICULO_FN = re.compile(r"^art-0*(\d+(?:-[a-z]+)*)\.md$", re.I)


def build_index(inputs_dir: Path) -> dict[str, Path]:
    """glob art-*.md -> {numero_canonico: path}. Construido una vez por request."""
    idx: dict[str, Path] = {}
    for p in sorted(inputs_dir.glob("art-*.md")):
        m = RE_ARTICULO_FN.match(p.name)
        if m:
            idx[canonicalizar_numero(m.group(1))] = p
    return idx


def formatear_cita(numero_canonico: str) -> str:
    """'157'->'art. 157 CF'; '184-bis'->'art. 184 bis CF'. NO devolver el slug crudo como cita."""
    return "art. " + numero_canonico.replace("-", " ") + " CF"


def parse_header(linea: str) -> dict:
    """Header H3 -> {libro, titulo, capitulo|None}. libro incluye la parte (convención cf_pba).
    Tres separadores: em/en-dash (nº | resto), ' - ' (libro - parte, queda dentro de libro),
    middot '·' (libro | titulo | capitulo). Recorta la cola modificatoria '(...)' antes de splitear."""
    vacio = {"libro": None, "titulo": None, "capitulo": None}
    partes = re.split(r"\s+[—–]\s+", linea.strip().lstrip("#").strip(), maxsplit=1)
    if len(partes) != 2:
        return vacio
    resto = re.sub(r"\s*\([^)]*\)\s*$", "", partes[1]).strip()   # recorta cola (...)
    segs = [s.strip() for s in resto.split("·")]
    return {
        "libro": segs[0] if len(segs) > 0 and segs[0] else None,
        "titulo": segs[1] if len(segs) > 1 else None,
        "capitulo": segs[2] if len(segs) > 2 else None,
    }
