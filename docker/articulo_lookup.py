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
    """'157'->'157'; '184 bis'|'184bis'|'184-bis'->'184-bis'; 'quinques'/'quinqués'/'quinquies'->'184-quinquies'.
    Tolera inputs naturales: puntuación final ('157.'->'157') y ceros a la izquierda ('0157'->'157')."""
    s = raw.strip().lower()
    s = re.sub(r"^art(?:[íi]culos?|s?)\.?\s*", "", s)   # quita 'art.'/'art'/'artículo'
    s = s.strip(" .,;:")                                 # saca puntuación final ('157.'->'157')
    s = re.sub(r"\b0+(\d)", r"\1", s)                    # ceros a la izquierda ('0157'->'157')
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


# Marcador modificatorio entre paréntesis: "(... por|según L.. <4-5 dígitos> ...)".
# \b evita que "segundo" matchee como "según"; L[a-zíé]* tolera "Ley"/"Ly" (typos de la fuente).
RE_MARCADOR = re.compile(
    r"\(([^)]*?(?:\bpor\b|\bseg[úu]n\b)\s+L[a-zíé]*\s*N?°?\s*\d{4,5}[^)]*?)\)", re.I
)
# Derogación de ARTÍCULO COMPLETO: "derogad" al inicio del paréntesis (opcionalmente tras "artículo ").
# NO matchea "(Inciso ... DEROGADO ...)" ni "(Último párrafo DEROGADO ...)" → derogación PARCIAL = el
# artículo sigue VIGENTE. Cubre art-0206 "(DEROGADO POR ART. 110 DE LA LEY ...)" que RE_MARCADOR no toma
# (la "LEY" no va tras por/según).
RE_DEROGADO_COMPLETO = re.compile(r"\(\s*(?:art[íi]culo\s+)?derogad", re.I)


def extraer_marcadores(texto: str) -> tuple[list[str], bool]:
    """(texto_segun deduplicado preservando orden, derogado). `derogado` = el ARTÍCULO ENTERO está derogado;
    una derogación de inciso/párrafo NO lo marca (el artículo sigue vigente)."""
    derogado = bool(RE_DEROGADO_COMPLETO.search(texto))
    texto_segun: list[str] = []
    for inner in RE_MARCADOR.findall(texto):
        inner = re.sub(r"\s+", " ", inner).strip()
        if re.search(r"derogad", inner, re.I):
            continue   # las derogaciones (parciales o completas) no son texto_segun
        if inner not in texto_segun:
            texto_segun.append(inner)
    return texto_segun, derogado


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


def load_articulo(numero_canonico: str, path: Path) -> dict:
    """Ensambla el dict del artículo desde `path`. Asume que `path` existe (lo lee directo);
    se invoca vía `resolve`, que ya resolvió nº->path por `build_index` antes de llamar."""
    contenido = path.read_text(encoding="utf-8")
    lineas = contenido.splitlines()
    header = lineas[0] if lineas else ""
    cuerpo = "\n".join(lineas[1:]).strip()
    meta = parse_header(header)
    texto_segun, derogado = extraer_marcadores(contenido)   # header + cuerpo
    return {
        "articulo": formatear_cita(numero_canonico),
        "libro": meta["libro"],
        "titulo": meta["titulo"],
        "capitulo": meta["capitulo"],
        "texto": cuerpo,
        "texto_segun": texto_segun,
        "derogado": derogado,
        "source": path.name,
    }


def resolve(raw: str, inputs_dir: Path) -> dict | None:
    """nº crudo -> dict del artículo, o None si no existe."""
    key = canonicalizar_numero(raw)
    path = build_index(inputs_dir).get(key)
    return load_articulo(key, path) if path is not None else None


def es_articulo_derogado(articulo: str | None, inputs_dir: Path,
                         cache: dict[str, bool] | None = None) -> bool:
    """¿El artículo ENTERO está derogado? Resuelve el flag desde el .md fuente (no del texto del chunk).

    Para el path semántico de `/retrieve`: un artículo derogado largo se parte en varios chunks y los
    posteriores al marcador in-band pierden el `(DEROGADO …)` en su texto — pero el flag es a nivel
    ARTÍCULO, así que igual sale True. `cache` (opcional) memoiza por clave canónica dentro de un request
    para no parsear el mismo artículo dos veces (≤ k lecturas de disco)."""
    if not articulo:
        return False
    clave = canonicalizar_numero(articulo)
    if cache is not None and clave in cache:
        return cache[clave]
    art = resolve(articulo, inputs_dir)
    val = bool(art and art.get("derogado"))
    if cache is not None:
        cache[clave] = val
    return val
