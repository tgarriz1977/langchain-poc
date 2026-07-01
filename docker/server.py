"""LangChain + LangGraph PoC — Multi-mode RAG API with Smart Query Router.

Modes:
  simple       — Basic vector search via LangChain Qdrant
  multi-query  — MultiQueryRetriever (generates query variations)
  agent        — LangGraph agent with retrieval tool (decision-making)
  chat         — Vector search with conversation memory
  direct       — Direct LLM response without RAG (for out-of-context questions)

Smart Query Router:
  POST /query-smart — Auto-classifies the question and selects the optimal mode
"""

import os
import re
import json
import time
import tempfile
import logging
from pathlib import Path
from typing import Optional
from contextlib import asynccontextmanager

import httpx
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field
from openai import AsyncOpenAI
from articulo_lookup import build_index, canonicalizar_numero, es_articulo_derogado, load_articulo, resolve
from fallo_lookup import build_fallo_chunks, parse_frontmatter, assert_expected_collection, resolve as resolve_fallo

from langchain_openai import ChatOpenAI
from langchain_qdrant import QdrantVectorStore
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain.retrievers.multi_query import MultiQueryRetriever
from langchain.memory import ConversationBufferMemory
from langchain.chains import ConversationalRetrievalChain
from langchain.tools import Tool
from langgraph.graph import StateGraph, END, START
from langchain_core.messages import ToolMessage
from typing_extensions import TypedDict, Annotated, Sequence
from langgraph.graph.message import add_messages

# ── Config ─────────────────────────────────────────────────────────────────

LLM_MODEL      = os.getenv("LLM_MODEL", "Arba/Qwen-Flash")
LLM_API_KEY    = os.getenv("LLM_API_KEY", "sk-cf4MDytpGq0Jae2Kz6DvzA")
LLM_API_BASE   = os.getenv("LLM_API_BASE", "https://apillm.test.arba.gov.ar")

EMBED_MODEL    = os.getenv("EMBED_MODEL", "Qwen/Qwen3-Embedding-0.6B")
EMBED_API_BASE = os.getenv("EMBED_API_BASE", "http://qwen-embedding-svc.vllm:8000")
# Opcional: bearer token para el endpoint de embeddings. Vacío (default) = sin auth,
# como el vLLM de embeddings in-cluster. Seteado = se manda `Authorization: Bearer <key>`
# (p.ej. cuando EMBED_API_BASE apunta a litellm/apillm, que exige key).
EMBED_API_KEY  = os.getenv("EMBED_API_KEY", "")
EMBED_DIM      = int(os.getenv("EMBED_DIM", "1024"))
EMBED_BATCH    = int(os.getenv("EMBED_BATCH", "32"))
EMBED_TIMEOUT  = int(os.getenv("EMBED_TIMEOUT", "120"))

QDRANT_URL     = os.getenv("QDRANT_URL", "http://qdrant-service.rag-system:6333")
QDRANT_COLL    = os.getenv("QDRANT_COLLECTION", "langchain-poc")

# Guard por-instancia: si se setea, /reindex solo puede tocar esta colección (protege a CF/apremios/juris
# de un QDRANT_COLLECTION cruzado). Unset (default) => sin guard => CF/apremios sin cambios.
EXPECTED_COLLECTION = os.getenv("EXPECTED_COLLECTION", "") or None

DOCLING_URL    = os.getenv("DOCLING_ENDPOINT", "http://docling.rag-system:5001")

# Chunking defaults (overridable per-request via /reindex body — Task 4.2)
CHUNK_SIZE     = int(os.getenv("CHUNK_SIZE", "1000"))
CHUNK_OVERLAP  = int(os.getenv("CHUNK_OVERLAP", "200"))

# art-0157.md -> "157"; art-0184-bis.md -> "184-bis" (Task 4.2 metadata articulo)
RE_ARTICULO_FN = re.compile(r"^art-0*(\d+(?:-[a-z]+)*)\.md$", re.I)

DATA_DIR       = Path(os.getenv("DATA_DIR", "/app/data"))
INPUTS_DIR     = DATA_DIR / "inputs"
INPUTS_DIR.mkdir(parents=True, exist_ok=True)

logging.basicConfig(level=logging.INFO)
log = logging.getLogger("langchain-poc")

# ── LangFuse tracing config ────────────────────────────────────────────────

LANGFUSE_SECRET_KEY = os.getenv("LANGFUSE_SECRET_KEY", "")
LANGFUSE_PUBLIC_KEY = os.getenv("LANGFUSE_PUBLIC_KEY", "")
LANGFUSE_HOST       = os.getenv("LANGFUSE_HOST", "")

langfuse_handler = None
if LANGFUSE_SECRET_KEY and LANGFUSE_PUBLIC_KEY and LANGFUSE_HOST:
    try:
        from langfuse.langchain import CallbackHandler
        langfuse_handler = CallbackHandler(public_key=LANGFUSE_PUBLIC_KEY)
        log.info("LangFuse tracing enabled — host: %s", LANGFUSE_HOST)
    except Exception as e:
        log.warning("LangFuse not available: %s", e)
else:
    log.info("LangFuse tracing disabled — set LANGFUSE_SECRET_KEY, LANGFUSE_PUBLIC_KEY, LANGFUSE_HOST")

# ── Globals (lazy init) ────────────────────────────────────────────────────

llm: Optional[ChatOpenAI] = None
embeddings = None  # type: ignore
vector_store: Optional[QdrantVectorStore] = None
retriever: Optional[QdrantVectorStore.as_retriever.__class__] = None  # type: ignore
chat_memory: Optional[ConversationBufferMemory] = None
app_state: dict = {"index_loaded": False, "docling_ok": False}


def get_llm():
    global llm
    if llm is None:
        llm = ChatOpenAI(
            model=LLM_MODEL,
            api_key=LLM_API_KEY,
            base_url=LLM_API_BASE,
            temperature=0,
        )
    return llm


def get_embeddings():
    global embeddings
    if embeddings is None:
        from langchain_core.embeddings import Embeddings

        class VLLMEmbeddings(Embeddings):
            """Custom embeddings using httpx directly for vLLM (bypasses langchain_openai bug)."""
            def __init__(self, model, api_base, api_key=""):
                super().__init__()
                self.model = model
                self._api_base = api_base.rstrip("/") + "/v1/embeddings"
                # Sin key => sin header (vLLM in-cluster, comportamiento previo).
                # Con key => Bearer (p.ej. litellm/apillm, que exige auth).
                self._headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}

            def embed_documents(self, texts):
                return self._embed(texts)

            def embed_query(self, text):
                return self._embed([text])[0]

            def _embed(self, texts):
                """Batchea para no saturar al 4B compartido (50-100s/req bajo contención)."""
                out = []
                for i in range(0, len(texts), EMBED_BATCH):
                    batch = texts[i:i + EMBED_BATCH]
                    resp = httpx.post(
                        self._api_base,
                        json={"input": batch, "model": self.model, "encoding_format": "float"},
                        headers=self._headers,
                        timeout=EMBED_TIMEOUT,
                    )
                    resp.raise_for_status()
                    out.extend(d["embedding"] for d in resp.json()["data"])
                return out

        embeddings = VLLMEmbeddings(model=EMBED_MODEL, api_base=EMBED_API_BASE, api_key=EMBED_API_KEY)
    return embeddings


def get_vector_store():
    global vector_store
    if vector_store is None:
        emb = get_embeddings()
        vector_store = QdrantVectorStore.from_existing_collection(
            embedding=emb,
            url=QDRANT_URL,
            collection_name=QDRANT_COLL,
        )
        app_state["index_loaded"] = True
    return vector_store


def get_retriever(k: int = 5):
    vs = get_vector_store()
    return vs.as_retriever(search_kwargs={"k": k})


def get_chat_memory():
    global chat_memory
    if chat_memory is None:
        chat_memory = ConversationBufferMemory(
            memory_key="chat_history",
            return_messages=True,
            output_key="answer",
        )
    return chat_memory


# ── Docling ────────────────────────────────────────────────────────────────

async def check_docling():
    try:
        async with httpx.AsyncClient(timeout=5) as client:
            r = await client.get(f"{DOCLING_URL}/health")
            app_state["docling_ok"] = r.status_code == 200
    except Exception:
        app_state["docling_ok"] = False
    return app_state["docling_ok"]


SUPPORTED_EXTENSIONS = {".txt", ".md", ".csv", ".json", ".html", ".htm", ".pdf", ".docx"}


async def convert_via_docling(file_path: Path) -> Optional[str]:
    """Send a PDF/DOCX to Docling, return extracted markdown."""
    try:
        async with httpx.AsyncClient(timeout=120) as client:
            with open(file_path, "rb") as f:
                r = await client.post(
                    f"{DOCLING_URL}/v1/convert/file",
                    files={"file": (file_path.name, f, "application/octet-stream")},
                    data={"to_markdown": True},
                )
            if r.status_code == 200:
                data = r.json()
                if "document" in data and "md_content" in data["document"]:
                    return data["document"]["md_content"]
                return data.get("markdown") or data.get("text") or data.get("content")
            log.warning("Docling returned %s: %s", r.status_code, r.text[:200])
    except Exception as e:
        log.error("Docling error: %s", e)
    return None


# ── Ingestion ──────────────────────────────────────────────────────────────

def index_documents(chunk_size: int = None, chunk_overlap: int = None):
    """Rebuild Qdrant desde INPUTS_DIR. Guard por-instancia. Dos corpus: juris (.md con front-matter ->
    metadata + chunk de holding) y CF (filename art-NNNN.md)."""
    global vector_store
    assert_expected_collection(QDRANT_COLL, EXPECTED_COLLECTION)

    cs = chunk_size or CHUNK_SIZE
    co = chunk_overlap or CHUNK_OVERLAP

    texts, metadatas = [], []
    for fpath in INPUTS_DIR.iterdir():
        if not fpath.is_file():
            continue
        content = fpath.read_text(encoding="utf-8", errors="replace")
        if not content.strip():
            continue
        fm, _ = parse_frontmatter(content)
        if fm.get("cita_canonica"):            # documento de jurisprudencia
            t, m = build_fallo_chunks(content, fpath.name)
            texts.extend(t); metadatas.extend(m)
        else:                                   # CF u otro: comportamiento previo intacto
            meta = {"source": fpath.name}
            am = RE_ARTICULO_FN.match(fpath.name)
            if am:
                meta["articulo"] = am.group(1)
            texts.append(content); metadatas.append(meta)

    if not texts:
        log.warning("No documents to index")
        return

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=cs, chunk_overlap=co, separators=["\n\n", "\n", ".", " ", ""],
    )
    chunks = splitter.create_documents(texts, metadatas=metadatas)

    emb = get_embeddings()
    try:
        from qdrant_client import QdrantClient
        qc = QdrantClient(url=QDRANT_URL)
        qc.delete_collection(QDRANT_COLL)
    except Exception:
        pass

    vector_store = QdrantVectorStore.from_documents(
        chunks, embedding=emb, url=QDRANT_URL, collection_name=QDRANT_COLL,
    )
    app_state["index_loaded"] = True
    log.info("Indexed %d chunks in Qdrant collection '%s'", len(chunks), QDRANT_COLL)


# ── LangGraph Agent ────────────────────────────────────────────────────────

def _merge_sources(left: list[str], right: list[str]) -> list[str]:
    return list(set((left or []) + (right or [])))


class AgentState(TypedDict):
    messages: Annotated[Sequence, add_messages]
    sources: Annotated[list[str], _merge_sources]


def create_agent_graph():
    """Build a simple LangGraph that decides: retrieve or answer directly."""

    retrieval_tool = Tool(
        name="retrieve_docs",
        func=lambda q: "\n\n".join(
            d.page_content for d in get_retriever().invoke(q)
        ),
        description="Search the indexed documents for information. Use this when the user asks about the documents.",
    )

    tools = [retrieval_tool]
    llm_agent = get_llm().bind_tools(tools)

    def should_continue(state: AgentState):
        last_msg = state["messages"][-1]
        return "tools" if last_msg.tool_calls else END

    def call_model(state: AgentState):
        response = llm_agent.invoke(state["messages"])
        return {"messages": [response]}

    def call_tool(state: AgentState):
        last_msg = state["messages"][-1]
        sources = list(state.get("sources", []))
        for tc in last_msg.tool_calls:
            if tc["name"] == "retrieve_docs":
                arg = tc["args"].get("__arg1", tc["args"].get("q", tc["args"].get("query", "")))
                docs = get_retriever().invoke(arg)
                for d in docs:
                    src = d.metadata.get("source")
                    if src and src not in sources:
                        sources.append(src)
                result = "\n\n".join(d.page_content for d in docs)
                from langchain_core.messages import ToolMessage
                return {
                    "messages": [ToolMessage(content=result, tool_call_id=tc["id"])],
                    "sources": sources
                }
        return {"messages": []}

    builder = StateGraph(AgentState)
    builder.add_node("agent", call_model)
    builder.add_node("action", call_tool)
    builder.add_edge(START, "agent")
    builder.add_conditional_edges("agent", should_continue, {"tools": "action", END: END})
    builder.add_edge("action", "agent")

    return builder.compile()


# ── API ────────────────────────────────────────────────────────────────────

@asynccontextmanager
async def lifespan(app: FastAPI):
    await check_docling()
    # Don't block startup on Qdrant — it will lazy-load on first query
    log.info("Qdrant index will be loaded on first query (lazy init)")
    yield


app = FastAPI(title="LangChain + LangGraph PoC", version="1.0.0", lifespan=lifespan)


class QueryRequest(BaseModel):
    query: str
    mode: str = "simple"  # simple | multi-query | agent | chat


class QueryResponse(BaseModel):
    answer: str
    mode: str
    sources: list[str] = []
    contexts: list[str] = []


class ChatRequest(BaseModel):
    message: str


# ── /retrieve contract (ADR-003) ─────────────────────────────────────────────

class RetrieveRequest(BaseModel):
    query: str
    k: int = 5


class RetrieveChunk(BaseModel):
    text: str
    articulo: Optional[str] = None
    derogado: bool = False   # artículo (entero) derogado — señal de grounding para el path semántico
    source: str = ""
    score: float = 0.0
    metadata: dict = {}


class RetrieveResponse(BaseModel):
    chunks: list[RetrieveChunk]


class ArticuloResponse(BaseModel):
    articulo: str
    libro: Optional[str] = None
    titulo: Optional[str] = None
    capitulo: Optional[str] = None
    texto: str
    texto_segun: list[str] = []
    derogado: bool = False
    source: str


class ArticulosRequest(BaseModel):
    numeros: list[str] = Field(..., max_length=1000)  # cota dura del body (> el cap post-dedup de 200)


class ArticulosResponse(BaseModel):
    encontrados: list[ArticuloResponse]
    faltantes: list[str]


# ── /health ────────────────────────────────────────────────────────────────

@app.get("/health")
async def health():
    inputs = list(INPUTS_DIR.iterdir()) if INPUTS_DIR.exists() else []
    return {
        "status": "ok",
        "index_loaded": app_state["index_loaded"],
        "docling_available": app_state["docling_ok"],
        "inputs_count": len(inputs),
    }


# ── /ingest ────────────────────────────────────────────────────────────────

@app.post("/ingest")
async def ingest(file: UploadFile = File(...)):
    ext = Path(file.filename).suffix.lower()

    if ext not in SUPPORTED_EXTENSIONS:
        raise HTTPException(400, f"Unsupported file type: {ext}")

    temp_path = DATA_DIR / f"upload_{file.filename}"
    with open(temp_path, "wb") as f:
        content = await file.read()
        f.write(content)

    if ext in {".pdf", ".docx"}:
        if not app_state["docling_ok"]:
            raise HTTPException(503, "Docling not available for PDF/DOCX conversion")
        markdown = await convert_via_docling(temp_path)
        if markdown is None:
            raise HTTPException(500, "Docling conversion failed")
        out_path = INPUTS_DIR / f"{file.filename}.md"
        out_path.write_text(markdown, encoding="utf-8")
        log.info("Converted %s -> %s via Docling (%d chars)", file.filename, out_path.name, len(markdown))
    else:
        import shutil
        shutil.move(str(temp_path), str(INPUTS_DIR / file.filename))
        log.info("Saved %s directly to inputs", file.filename)

    if temp_path.exists():
        temp_path.unlink()

    return {"status": "ok", "file": file.filename, "action": "converted" if ext in {".pdf", ".docx"} else "saved"}


# ── /inputs ────────────────────────────────────────────────────────────────

@app.get("/inputs")
async def list_inputs():
    if not INPUTS_DIR.exists():
        return {"files": []}
    files = []
    for f in INPUTS_DIR.iterdir():
        if f.is_file():
            files.append({"name": f.name, "size_bytes": f.stat().st_size})
    return {"files": files}


@app.delete("/inputs")
def clear_inputs():
    """Wipe all input files (used by the sweep to switch between variants)."""
    n = 0
    for p in INPUTS_DIR.iterdir():
        if p.is_file():
            p.unlink()
            n += 1
    return {"status": "ok", "deleted": n}


# ── /reindex ───────────────────────────────────────────────────────────────

class ReindexRequest(BaseModel):
    chunk_size: Optional[int] = None
    chunk_overlap: Optional[int] = None


@app.post("/reindex")
async def reindex(req: ReindexRequest = ReindexRequest()):
    try:
        index_documents(chunk_size=req.chunk_size, chunk_overlap=req.chunk_overlap)
    except ValueError as e:
        raise HTTPException(409, str(e))
    return {"status": "ok", "message": f"Index rebuilt in Qdrant collection '{QDRANT_COLL}'"}


# ── /query ─────────────────────────────────────────────────────────────────

def _deduplicate_sources(sources: list[str]) -> list[str]:
    seen = set()
    deduped = []
    for s in sources:
        if s and s not in seen:
            seen.add(s)
            deduped.append(s)
    return deduped


def _simple_query(query: str) -> QueryResponse:
    ret = get_retriever()
    docs = ret.invoke(query)
    context = "\n\n".join(d.page_content for d in docs)
    prompt = f"""Answer the question based on the context below.

Context:
{context}

Question: {query}

Answer (in Spanish):"""
    _lf_config = {'callbacks': [langfuse_handler]} if langfuse_handler else {}
    answer = get_llm().invoke(prompt, config=_lf_config)
    sources = _deduplicate_sources([d.metadata.get("source", "") for d in docs if d.metadata.get("source")])
    return QueryResponse(
        answer=answer.content,
        mode="simple",
        sources=sources,
        contexts=[d.page_content for d in docs],
    )


def _multi_query(query: str) -> QueryResponse:
    ret = get_retriever(k=5)
    mq_retriever = MultiQueryRetriever.from_llm(
        retriever=ret,
        llm=get_llm(),
    )
    _lf_config = {'callbacks': [langfuse_handler]} if langfuse_handler else {}
    docs = mq_retriever.invoke(query, config=_lf_config)
    context = "\n\n".join(d.page_content for d in docs)
    prompt = f"""Answer the question based on the context below.

Context:
{context}

Question: {query}

Answer (in Spanish):"""
    answer = get_llm().invoke(prompt, config=_lf_config)
    sources = _deduplicate_sources([d.metadata.get("source", "") for d in docs if d.metadata.get("source")])
    return QueryResponse(
        answer=answer.content,
        mode="multi-query",
        sources=sources,
        contexts=[d.page_content for d in docs],
    )


def _agent_query(query: str) -> QueryResponse:
    graph = create_agent_graph()
    _lf_config = {'callbacks': [langfuse_handler]} if langfuse_handler else {}
    result = graph.invoke({"messages": [("human", query)], "sources": []}, config=_lf_config)
    last_msg = result["messages"][-1]
    return QueryResponse(
        answer=last_msg.content,
        mode="agent",
        sources=result.get("sources", []),
        contexts=[m.content for m in result["messages"] if isinstance(m, ToolMessage)],
    )


def _chat_query(query: str) -> QueryResponse:
    mem = get_chat_memory()
    qa = ConversationalRetrievalChain.from_llm(
        llm=get_llm(),
        retriever=get_retriever(k=5),
        memory=mem,
        verbose=False,
        return_source_documents=True,
    )
    _lf_config = {'callbacks': [langfuse_handler]} if langfuse_handler else {}
    result = qa.invoke({"question": query}, config=_lf_config)
    docs = result.get("source_documents", [])
    sources = _deduplicate_sources([d.metadata.get("source", "") for d in docs if d.metadata.get("source")])
    return QueryResponse(
        answer=result["answer"],
        mode="chat",
        sources=sources,
        contexts=[d.page_content for d in docs],
    )


def _direct_query(query: str) -> QueryResponse:
    _lf_config = {'callbacks': [langfuse_handler]} if langfuse_handler else {}
    answer = get_llm().invoke(query, config=_lf_config)
    return QueryResponse(
        answer=answer.content,
        mode="direct",
        sources=[],
    )


# ── Smart Query Router ──────────────────────────────────────────────────────

TYPE_TO_MODE = {
    "exacta": "simple",
    "tematica": "multi-query",
    "comparacion": "agent",
    "chat": "chat",
    "fuera-de-contexto": "direct",
}

_EXACTA_KEYWORDS = [
    "cuál es el monto", "cuál es el importe", "cuánto es",
    "qué fecha", "cuál es el número", "cuál es el cuit",
    "cuál es el proveedor", "qué proveedor", "número de orden",
    "número de oc", "importe total", "monto total",
    "detalle", "cuál es el total", "lista los items", "listá los ítems",
]
_COMPARACION_KEYWORDS = [
    "compar", "diferencia entre", "vs ", " versus", "mejor", "peor",
    "más alto", "más bajo", "mayor", "menor", "distinto",
]
_FUERA_CONTEXTO_KEYWORDS = [
    "capital de", "presidente de", "receta", "cocinar", "huevo frito",
    "clima", "temperatura", "deporte", "fútbol", "película",
    "canción", "playa", "vacaciones", "cumpleaños", "mascota",
    "universo", "planeta", "historia de", "inventor", "color",
]


def _pre_classify(query: str) -> str | None:
    q = query.lower().strip()
    for kw in _FUERA_CONTEXTO_KEYWORDS:
        if kw in q:
            return "fuera-de-contexto"
    for kw in _EXACTA_KEYWORDS:
        if kw in q:
            return "exacta"
    for kw in _COMPARACION_KEYWORDS:
        if kw in q:
            return "comparacion"
    return None


CLASSIFICATION_PROMPT = """Sos un clasificador de preguntas para un sistema RAG de órdenes de compra.

Clasificá la pregunta en EXACTAMENTE UNO de estos 5 tipos:

1. **exacta**: Pregunta sobre un DATO LITERAL Y PUNTUAL. Busca un valor específico: monto, fecha, número de OC, nombre de proveedor, CUIT, items de una OC concreta.
   ✅ ej: "¿Cuánto es el monto de la OC 4041-25?"
   ✅ ej: "¿Qué fecha tiene el documento IF-2025-12214218?"
   ❌ NO es exacta si pide comparar o resumir

2. **tematica**: Pregunta sobre TEMAS, PATRONES O TENDENCIAS que abarcan VARIOS documentos.
   ✅ ej: "¿Qué temas cubren estas órdenes de compra?"
   ✅ ej: "¿Cuántas OC superan el millón de pesos?"
   ✅ ej: "¿Qué tipo de servicios contrata ARBA?"
   ❌ NO es temática si pregunta por una OC específica

3. **comparacion**: Pregunta que COMPARA DOS O MÁS elementos.
   ✅ ej: "Compará las OC de Sicoli y Casal"
   ✅ ej: "¿Cuál es la diferencia entre Resolución e INT?"
   ✅ ej: "¿Cuál es el monto más alto entre TE FITI y Distribon?"

4. **chat**: Pregunta conversacional que retoma el hilo de una conversación anterior.
   ✅ ej: "Seguime explicando"
   ✅ ej: "¿Y cómo se calcula eso?"
   ✅ ej: "Dame más detalles del punto anterior"
   ❌ NO es chat si es la primera pregunta o no referencia conversación previa

5. **fuera-de-contexto**: Pregunta que NO TIENE NADA QUE VER con órdenes de compra, proveedores, montos, servicios administrativos.
   ✅ ej: "¿Cuál es la capital de Francia?"
   ✅ ej: "¿Cómo se hace un huevo frito?"
   ✅ ej: "¿Quién ganó el mundial?"
   ❌ NO es fuera-de-contexto si menciona OC, proveedores, montos, servicios

Respondé SOLO con una palabra: exacta, tematica, comparacion, chat, o fuera-de-contexto.

Pregunta: {query}"""


async def classify_question(query: str) -> str:
    pre = _pre_classify(query)
    if pre:
        log.info(f"SmartRouter: pre-classified as '{pre}'")
        return pre

    client = AsyncOpenAI(base_url=LLM_API_BASE, api_key=LLM_API_KEY)
    try:
        resp = await client.chat.completions.create(
            model=LLM_MODEL,
            messages=[
                {"role": "system", "content": CLASSIFICATION_PROMPT.format(query=query)},
            ],
            temperature=0.0,
            max_tokens=20,
        )
    except Exception as e:
        log.warning(f"SmartRouter: LLM classification failed: {e}")
        return "tematica"

    raw = (resp.choices[0].message.content or "").strip().lower()
    valid_types = {"exacta", "tematica", "comparacion", "chat", "fuera-de-contexto"}
    for t in valid_types:
        if t in raw:
            log.info(f"SmartRouter: LLM classified as '{t}'")
            return t
    log.warning(f"SmartRouter: unknown output '{raw}', defaulting to tematica")
    return "tematica"


class SmartQueryRequest(BaseModel):
    query: str = Field(min_length=3, description="La pregunta del usuario")


class SmartQueryResponse(BaseModel):
    answer: str
    mode_used: str
    question_type: str
    sources: list[str] = []
    latency_ms: Optional[float] = None


@app.post("/query", response_model=QueryResponse)
async def query(req: QueryRequest):
    # Lazy load: try to load Qdrant on every query if index not ready
    if not app_state["index_loaded"]:
        try:
            get_vector_store()
        except Exception:
            pass
    if not app_state["index_loaded"]:
        raise HTTPException(400, "No index loaded. Upload documents and call /reindex first")

    mode = req.mode.strip().lower()

    if mode == "simple":
        return _simple_query(req.query)
    elif mode == "multi-query":
        return _multi_query(req.query)
    elif mode == "agent":
        return _agent_query(req.query)
    elif mode == "chat":
        return _chat_query(req.query)
    else:
        raise HTTPException(400, f"Unknown mode: {mode}. Use: simple, multi-query, agent, chat")


# ── /retrieve (ADR-003) ──────────────────────────────────────────────────────

@app.post("/retrieve", response_model=RetrieveResponse)
def retrieve(req: RetrieveRequest):
    """Contrato retrieval-only para Apremia (ADR-003): chunks crudos + metadata, sin LLM."""
    vs = get_vector_store()   # mismo accessor lazy que usa get_retriever()
    hits = vs.similarity_search_with_score(req.query, k=req.k)
    derogado_cache: dict[str, bool] = {}   # memoiza por nº canónico dentro del request (≤ k lecturas de .md)
    return RetrieveResponse(chunks=[
        RetrieveChunk(
            text=doc.page_content,
            articulo=doc.metadata.get("articulo"),
            derogado=es_articulo_derogado(doc.metadata.get("articulo"), INPUTS_DIR, derogado_cache),
            source=doc.metadata.get("source", ""),
            score=float(score),
            metadata={k: v for k, v in doc.metadata.items() if k not in ("source", "articulo")},
        )
        for doc, score in hits
    ])


# ── /articulo[s] — lookup exacto (Fase 2, ADR-004) ───────────────────────────

MAX_BATCH_ARTICULOS = 200


@app.get("/articulo/{numero}", response_model=ArticuloResponse)
def get_articulo(numero: str):
    """Lookup determinístico por nº de artículo del CF (lee art-NNNN.md, sin embedding/Qdrant)."""
    art = resolve(numero, INPUTS_DIR)
    if art is None:
        raise HTTPException(404, f"Artículo no encontrado: {numero}")
    return ArticuloResponse(**art)


@app.post("/articulos", response_model=ArticulosResponse)
def post_articulos(req: ArticulosRequest):
    """Batch de /articulo: dedup CANÓNICO + cap, devuelve encontrados + faltantes (clave canónica)."""
    idx = build_index(INPUTS_DIR)
    # dedup por clave canónica (no cruda): "157"/"art. 157"/"157 " -> un solo encontrado. Cap DESPUÉS del dedup.
    claves = list(dict.fromkeys(canonicalizar_numero(n) for n in req.numeros))[:MAX_BATCH_ARTICULOS]
    encontrados, faltantes = [], []
    for k in claves:
        path = idx.get(k)
        if path is None:
            faltantes.append(k)
        else:
            encontrados.append(ArticuloResponse(**load_articulo(k, path)))
    return ArticulosResponse(encontrados=encontrados, faltantes=faltantes)


# ── /fallo — lookup exacto de jurisprudencia (Fase 1, ADR-005) ───────────────

class FalloResponse(BaseModel):
    cita_canonica: str
    tribunal: Optional[str] = None
    caratula: str = ""
    fecha_fallo: Optional[str] = None
    regimen_aplicable: Optional[str] = None
    instancia: Optional[str] = None
    fuente_doctrina: Optional[str] = None
    holding_verificado_contra_fuente: bool = False
    fuente_url: str = ""
    holding: str = ""
    texto: str
    source: str


@app.get("/fallo/{cita:path}", response_model=FalloResponse)
def get_fallo(cita: str):
    """Lookup exacto de un fallo por cita canónica (Fallos T:P / causa-ID SCBA). Lee el .md del corpus juris.
    Pensado para la instancia juris; en una instancia CF devuelve 404 (ningún art-*.md tiene cita_canonica)."""
    f = resolve_fallo(cita, INPUTS_DIR)
    if f is None:
        raise HTTPException(404, f"Fallo no encontrado: {cita}")
    return FalloResponse(**f)


# ── /chat alias ────────────────────────────────────────────────────────────

@app.post("/chat")
async def chat(req: ChatRequest):
    return await query(QueryRequest(query=req.message, mode="chat"))


# ── OpenAI Compatibility Wrapper ───────────────────────────────────────────

class ChatMessage(BaseModel):
    role: str
    content: str


class ChatCompletionRequest(BaseModel):
    model: str = "langchain-poc:agent"
    messages: list[ChatMessage]
    temperature: float = 0.0
    max_tokens: int = 2048
    stream: bool = False


async def stream_response(query: str, mode: str, model_name: str):
    import asyncio
    import uuid
    from fastapi.concurrency import run_in_threadpool

    if mode == "smart":
        question_type = await classify_question(query)
        target_mode = TYPE_TO_MODE.get(question_type, "simple")
        log.info("OpenAI-smart: classified as '%s', using mode '%s'", question_type, target_mode)
        if target_mode == "direct":
            result = await run_in_threadpool(_direct_query, query)
        elif target_mode == "simple":
            result = await run_in_threadpool(_simple_query, query)
        elif target_mode == "multi-query":
            result = await run_in_threadpool(_multi_query, query)
        elif target_mode == "agent":
            result = await run_in_threadpool(_agent_query, query)
        elif target_mode == "chat":
            result = await run_in_threadpool(_chat_query, query)
        else:
            result = await run_in_threadpool(_simple_query, query)
    else:
        query_func = {
            "simple": _simple_query,
            "multi-query": _multi_query,
            "agent": _agent_query,
            "chat": _chat_query,
            "direct": _direct_query,
        }.get(mode, _simple_query)
        result = await run_in_threadpool(query_func, query)

    answer = result.answer
    if result.sources:
        deduped = _deduplicate_sources(result.sources)
        if deduped:
            answer += "\n\n**Fuentes:**\n" + "\n".join(f"- {s}" for s in deduped)

    chunk_id = f"chatcmpl-{uuid.uuid4().hex[:12]}"
    created_time = int(time.time())

    # First chunk with role
    first_chunk = {
        "id": chunk_id,
        "object": "chat.completion.chunk",
        "created": created_time,
        "model": model_name,
        "choices": [{
            "index": 0,
            "delta": {"role": "assistant", "content": ""},
            "finish_reason": None
        }]
    }
    yield f"data: {json.dumps(first_chunk)}\n\n"
    await asyncio.sleep(0.01)

    # Stream the content in chunks of 12 chars
    chunk_size = 12
    for i in range(0, len(answer), chunk_size):
        chunk_text = answer[i:i+chunk_size]
        chunk = {
            "id": chunk_id,
            "object": "chat.completion.chunk",
            "created": created_time,
            "model": model_name,
            "choices": [{
                "index": 0,
                "delta": {"content": chunk_text},
                "finish_reason": None
            }]
        }
        yield f"data: {json.dumps(chunk)}\n\n"
        await asyncio.sleep(0.005)

    # Final chunk
    final_chunk = {
        "id": chunk_id,
        "object": "chat.completion.chunk",
        "created": created_time,
        "model": model_name,
        "choices": [{
            "index": 0,
            "delta": {},
            "finish_reason": "stop"
        }]
    }
    yield f"data: {json.dumps(final_chunk)}\n\n"
    yield "data: [DONE]\n\n"


@app.post("/v1/chat/completions")
async def v1_chat_completions(req: ChatCompletionRequest):
    # Lazy load vector store
    if not app_state["index_loaded"]:
        try:
            get_vector_store()
        except Exception:
            pass

    # Extract mode from model name
    mode_map = {
        "langchain-poc:simple": "simple",
        "langchain-poc:multi-query": "multi-query",
        "langchain-poc:agent": "agent",
        "langchain-poc:chat": "chat",
        "langchain-poc:smart": "smart",
    }
    mode = mode_map.get(req.model, "agent")

    # Extract query from last user message
    query_text = ""
    for msg in reversed(req.messages):
        if msg.role == "user":
            query_text = msg.content
            break

    if not query_text:
        raise HTTPException(400, "No user message found")

    if req.stream:
        return StreamingResponse(
            stream_response(query_text, mode, req.model),
            media_type="text/event-stream",
        )

    # Non-streaming implementation
    import uuid
    from fastapi.concurrency import run_in_threadpool

    if mode == "smart":
        question_type = await classify_question(query_text)
        target_mode = TYPE_TO_MODE.get(question_type, "simple")
        log.info("OpenAI-smart: classified as '%s', using mode '%s'", question_type, target_mode)
        if target_mode == "direct":
            result = await run_in_threadpool(_direct_query, query_text)
        elif target_mode == "simple":
            result = await run_in_threadpool(_simple_query, query_text)
        elif target_mode == "multi-query":
            result = await run_in_threadpool(_multi_query, query_text)
        elif target_mode == "agent":
            result = await run_in_threadpool(_agent_query, query_text)
        elif target_mode == "chat":
            result = await run_in_threadpool(_chat_query, query_text)
        else:
            result = await run_in_threadpool(_simple_query, query_text)
    else:
        query_func = {
            "simple": _simple_query,
            "multi-query": _multi_query,
            "agent": _agent_query,
            "chat": _chat_query,
            "direct": _direct_query,
        }.get(mode, _simple_query)
        result = await run_in_threadpool(query_func, query_text)

    answer = result.answer
    if result.sources:
        deduped = _deduplicate_sources(result.sources)
        if deduped:
            answer += "\n\n**Fuentes:**\n" + "\n".join(f"- {s}" for s in deduped)

    return {
        "id": f"chatcmpl-{uuid.uuid4().hex[:12]}",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": req.model,
        "choices": [{
            "index": 0,
            "message": {"role": "assistant", "content": answer},
            "finish_reason": "stop",
        }],
        "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
    }


@app.get("/v1/models")
async def v1_models():
    return {
        "object": "list",
        "data": [
            {"id": "langchain-poc:simple", "object": "model", "created": int(time.time()), "owned_by": "langchain-poc"},
            {"id": "langchain-poc:multi-query", "object": "model", "created": int(time.time()), "owned_by": "langchain-poc"},
            {"id": "langchain-poc:agent", "object": "model", "created": int(time.time()), "owned_by": "langchain-poc"},
            {"id": "langchain-poc:chat", "object": "model", "created": int(time.time()), "owned_by": "langchain-poc"},
            {"id": "langchain-poc:smart", "object": "model", "created": int(time.time()), "owned_by": "langchain-poc"},
        ]
    }


# ── /query-smart ───────────────────────────────────────────────────────────

@app.post("/query-smart", response_model=SmartQueryResponse)
async def smart_query(req: SmartQueryRequest):
    start = time.time()

    question_type = await classify_question(req.query)
    mode = TYPE_TO_MODE.get(question_type, "simple")

    if mode == "direct":
        result = _direct_query(req.query)
    elif mode == "simple":
        result = _simple_query(req.query)
    elif mode == "multi-query":
        result = _multi_query(req.query)
    elif mode == "agent":
        result = _agent_query(req.query)
    elif mode == "chat":
        result = _chat_query(req.query)
    else:
        result = _simple_query(req.query)

    elapsed = (time.time() - start) * 1000
    return SmartQueryResponse(
        answer=result.answer,
        mode_used=mode,
        question_type=question_type,
        sources=result.sources,
        latency_ms=round(elapsed, 1),
    )


# ── Main ───────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("server:app", host="0.0.0.0", port=8000)
