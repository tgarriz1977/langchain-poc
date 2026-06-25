# LangChain + LangGraph — PoC RAG Multi-Modo

[LangChain](https://www.langchain.com/) + [LangGraph](https://langchain-ai.github.io/langgraph/) — framework para construir aplicaciones RAG con pipelines flexibles y agentes autónomos.

Este PoC expone 4 modos de consulta: vector search simple, multi-query retrieval, agente autónomo con LangGraph, y chat con memoria.

## Arquitectura

```
                    ┌───────────────────────────────────┐
                    │   ARBA API / Qwen-Thinking (LLM)  │
                    └──────────┬────────────────────────┘
                               │
                    ┌──────────▼────────────────────────┐
                    │  Qwen3-Embedding via vLLM         │
                    └──────────┬────────────────────────┘
                               │
┌──────────────┐    ┌──────────▼────────────────────────┐
│  Usuario /   │    │  LangChain API (Deployment)        │
│  Cliente     │───▶│  POST /ingest   - subir docs      │
│              │    │  POST /reindex  - indexar en Qdrant│
│              │    │  POST /query    - simple/multi     │
│              │    │                    /agent/chat     │
│              │    │  POST /chat     - con memoria      │
│              │    └──────┬──────────┬─────────────────┘
│              │           │          │
│              │    ┌──────▼──┐  ┌────▼──────────────┐
│              │    │ Docling │  │    Qdrant          │
│              │    │:5001    │  │  collection:       │
│              │    │ PDF→MD  │  │  langchain-poc     │
│              │    └─────────┘  └───────────────────┘
```

### Modos de consulta

| Modo | Descripcion |
|---|---|
| **simple** | Vector search directo sobre Qdrant via LangChain |
| **multi-query** | Genera variaciones de la pregunta, recupera de todas y combina resultados |
| **agent** | LangGraph StateGraph que decide autonomamente si recuperar documentos o responder |
| **chat** | Conversacional con memoria (ConversationBufferMemory) |

Los 4 modos están implementados con componentes oficiales de LangChain y LangGraph.
Cada uno usa un enfoque diferente de recuperación y generación, documentado
con sus referencias oficiales abajo.

## API para Apremia — `POST /retrieve` (retrieval-only)

Contrato pensado para que **ALIA-Apremia** consuma el RAG como *grounding normativo* (ADR-003 del bench `Rag/`):
devuelve los fragmentos crudos del corpus **con metadata de artículo**, SIN pasar por un LLM. Apremia inyecta esos
chunks en su propio prompt y mantiene su grounding obligatorio sobre texto normativo real.

```bash
curl -X POST $BASE_URL/retrieve -H 'Content-Type: application/json' \
  -d '{"query": "prescripción de las acciones del fisco para determinar tributos", "k": 5}'
```
```json
{ "chunks": [
  { "text": "### ARTÍCULO 157. — LIBRO PRIMERO...\n\nPrescriben por...",
    "articulo": "157", "source": "art-0157.md", "score": 0.633 }
] }
```

- `articulo`: número normalizado (`"157"`, `"184-bis"`), tomado de la metadata del chunk. **Requiere ingestar el corpus
  como un archivo por artículo** (`art-NNNN.md`) para que la atribución sea confiable — ver EXP-002.
- `score`: similitud de Qdrant (mayor = más cercano). Para descartar retrieval no-confiable, Apremia puede umbralar.
- Resultado de tuning (EXP-002, corpus Código Fiscal PBA): corpus por-artículo + `CHUNK_SIZE=1500`/`CHUNK_OVERLAP=200`
  + embeddings Qwen3-Embedding-4B → **recall@5=0.927, recall@10=0.976, MRR=0.859** sobre 41 consultas de apremio.
  Recomendado `k=10`.

Además, `POST /query` ahora incluye `contexts` (lista de textos recuperados) junto a `answer`/`sources`.



#### simple — Vector store retriever

Referencia oficial: [Vector store retriever](https://python.langchain.com/docs/how_to/vectorstore_retriever/)

Convierte el `QdrantVectorStore` en un retriever vía `as_retriever()`, que
envuelve la búsqueda por similitud y expone una interfaz `invoke()` simple.
Es el punto de partida estándar para RAG en LangChain.

```
Pregunta → embedding → Qdrant (búsqueda similitud) → contexto → LLM → respuesta
```

- **Cuándo usarlo:** preguntas concretas donde la respuesta está en un documento específico
- **Pros:** rápido, bajo consumo de LLM
- **Contras:** no explora múltiples perspectivas

---

#### multi-query — MultiQueryRetriever

Referencia oficial: [MultiQueryRetriever](https://python.langchain.com/docs/how_to/MultiQueryRetriever/)

Genera automáticamente **3-5 paráfrasis** de la pregunta original usando el LLM,
ejecuta todas contra el retriever subyacente, y **deduplica y combina** los
resultados. Mejora el recall cubriendo sinónimos y formulaciones alternativas.

```
"¿Qué dice sobre impuestos?"
         ↓
   ┌────┴────┐
   ├ "¿cuál es la normativa impositiva?"
   ├ "¿qué menciona sobre tributos?"
   ├ "¿cuáles son las obligaciones fiscales?"
   └──────────────────────────┘
         ↓
    Qdrant busca para cada una
         ↓
    Deduplica y combina chunks → LLM → respuesta
```

- **Cuándo usarlo:** cuando no estás seguro de cómo formular la pregunta, o
  cuando un solo query puede omitir información relevante
- **Pros:** mejor recall, cubre sinónimos y redacciones alternativas
- **Contras:** 3-5 llamadas a Qdrant por query, un poco más lento

---

#### agent — LangGraph StateGraph con tool binding

Referencia oficial: [LangGraph Agent Tutorial](https://langchain-ai.github.io/langgraph/tutorials/agent/)

Construye un **agente reactivo** con `StateGraph` que tiene una herramienta
(`retrieve_docs`) y **decide por sí mismo** — mediante una llamada al LLM —
si necesita buscar documentos o responder directamente. El agente itera
llamando herramientas hasta tener contexto suficiente.

```
Usuario: "¿qué dice el doc 5?"
         ↓
   ┌──────────────┐
   │  Agente LLM  │ ← decide si necesita buscar
   └──────┬───────┘
          │
   ┌──────▼───────┐
   │ retrieve_docs│ ← solo si el LLM decide que es necesario
   └──────┬───────┘
          │
   ┌──────▼───────┐
   │  Agente LLM  │ ← sintetiza y responde
   └──────────────┘
```

- **Cuándo usarlo:** queries donde no sabés si la respuesta está en los docs
  o el LLM puede responder de su conocimiento general
- **Pros:** flexible, evita búsquedas innecesarias, ciclo de decisión autónomo
- **Contras:** más llamadas al LLM, puede alucinar si decide no buscar

---

#### chat — Conversacional con memoria

Referencia oficial: [Chat with vector DB docs](https://python.langchain.com/docs/how_to/chat_vector_db_docs/)

Usa `ConversationalRetrievalChain` (o el patrón moderno
`create_history_aware_retriever` + `create_retrieval_chain`) combinado con
`ConversationBufferMemory`. Reformula la pregunta del usuario en contexto
del historial de chat, recupera documentos relevantes y responde.

```
Turno 1: "¿Qué dice sobre el impuesto a las ganancias?"
          → busca chunks + responde + guarda en memoria

Turno 2: "¿Y cómo se calcula?"
          → el LLM ya sabe que hablamos de ganancias
          → busca chunks + responde considerando el historial
```

- **Cuándo usarlo:** sesiones largas donde querés profundizar sin repetir contexto
- **Pros:** fluido, natural
- **Contras:** memoria en el pod (se pierde al reiniciar)

### Componentes

| Componente | Detalle |
|---|---|
| **LangChain API** | FastAPI que expone 4 modos de consulta + ingesta |
| **LangGraph** | StateGraph para el modo agente (decision autonomica) |
| **Vector store** | Qdrant compartido — coleccion `langchain-poc` |
| **LLM** | `Arba/Qwen-Thinking` via ARBA API |
| **Embeddings** | `Qwen3-Embedding-0.6B` (1024d) via vLLM |
| **PDFs** | Docling en `rag-system:5001` para conversion PDF→MD |

## Acceso via Ingress

Cuando el PoC este deployado con Ingress habilitado:

```bash
BASE_URL="https://langchain.test.arba.gov.ar"

# Health check
curl $BASE_URL/health
```

### Habilitar Ingress

```bash
helm upgrade --install langchain ./helm --namespace langchain \
  --set ingress.enabled=true
```

> La entrada DNS `langchain.test.arba.gov.ar` la creas vos apuntando al balanceador externo (el LB maneja SSL, el Ingress recibe HTTP).

## Deploy

```bash
cd ~/labs/langchain-poc
./deploy.sh langchain
# o Helm directo:
helm upgrade --install langchain ./helm --namespace langchain --create-namespace
```

## Ingesta e indexacion

```bash
BASE_URL="https://langchain.test.arba.gov.ar"

# Subir PDF (se convierte a MD via Docling)
curl -X POST $BASE_URL/ingest -F "file=@documento.pdf"

# Subir TXT/MD directo
curl -X POST $BASE_URL/ingest -F "file=@notas.txt"

# Ver docs subidos
curl $BASE_URL/inputs

# Indexar en Qdrant (necesario despues de subir docs)
curl -X POST $BASE_URL/reindex
```

## Consultar

```bash
BASE_URL="https://langchain.test.arba.gov.ar"

# Vector search simple
curl -X POST $BASE_URL/query \
  -H "Content-Type: application/json" \
  -d '{"query": "que dice sobre X?", "mode": "simple"}'

# Multi-query (genera variaciones de la pregunta)
curl -X POST $BASE_URL/query \
  -H "Content-Type: application/json" \
  -d '{"query": "que dice sobre X?", "mode": "multi-query"}'

# Agente autonomo (LangGraph)
curl -X POST $BASE_URL/query \
  -H "Content-Type: application/json" \
  -d '{"query": "compara los procesos A y B", "mode": "agent"}'

# Chat con memoria
curl -X POST $BASE_URL/query \
  -H "Content-Type: application/json" \
  -d '{"query": "seguime hablando del tema", "mode": "chat"}'

# Smart Query Router (clasificacion automatica)
curl -X POST $BASE_URL/query-smart \
  -H "Content-Type: application/json" \
  -d '{"query": "¿cuántas OC superan el millón?"}'
```

Respuesta:
```json
{
  "answer": "Según los documentos...",
  "mode_used": "multi-query",
  "question_type": "tematica",
  "latency_ms": 12450.3
}
```

## Smart Query Router

El endpoint `/query-smart` clasifica automáticamente la pregunta y elige
el modo óptimo para responderla, integrado directamente en `server.py`
(sin deployment separado).

### Flujo

```
Pregunta del usuario
        │
        ▼
┌───────────────────────────────┐
│  1. Pre-clasificación         │  ~0ms (keywords)
│     por keywords              │
└──────┬────────────────────────┘
       │ ¿hubo match?
  sí ──┤──► tipo detectado
  no ──┤
       ▼
┌───────────────────────────────┐
│  2. Clasificación por LLM     │  ~200ms (Qwen-Flash, temp=0.0)
│     (solo 15-20 tokens)       │
└──────┬────────────────────────┘
       │
       ▼
┌───────────────────────────────┐
│  3. Ejecutar con modo óptimo  │
└───────────────────────────────┘
```

### Mapeo tipo → modo

| Tipo detectado | Modo usado | Ejemplo |
|---------------|------------|---------|
| exacta | simple | "¿Cuál es el monto de la OC 4041-25?" |
| tematica | multi-query | "¿Qué servicios contrata ARBA?" |
| comparacion | agent | "Compará las OC de Sicoli y Casal" |
| chat | chat | "Seguime explicando" (retoma historial) |
| fuera-de-contexto | direct | "¿Cuál es la capital de Francia?" (sin RAG)

### Diferencia con LightRAG

A diferencia del smart router de LightRAG (que es un deployment acompañante
separado), el de LangChain está **embebido en el mismo server.py**. No
necesita pod extra — el endpoint `/query-smart` corre en el mismo proceso.

## Build de imagen

```bash
cd ~/labs/langchain-poc

# Buildear
docker build -t registry.arba.gov.ar/infraestructura/langchain:<tag> -f docker/Dockerfile docker/

# Pushear a Harbor
docker push registry.arba.gov.ar/infraestructura/langchain:<tag>

# Actualizar tag en helm/values.yaml y deployar
sed -i 's/tag: ".*"/tag: "<tag>"/' helm/values.yaml
helm upgrade --install langchain ./helm --namespace langchain --create-namespace
```

> El tag actual en produccion es `0.7`.

## Observabilidad con LangFuse

El tracing via [LangFuse](https://langfuse.test.arba.gov.ar) esta integrado y habilitado por defecto. Se configura via variables de entorno:

| Variable | Descripcion | Default |
|---|---|---|
| `LLM_MODEL` | Modelo LLM usado | `Arba/Qwen-Flash` |
| `LANGFUSE_SECRET_KEY` | Secret key del proyecto LangFuse | `sk-lf-...6567` |
| `LANGFUSE_PUBLIC_KEY` | Public key del proyecto LangFuse | `pk-lf-82d7...` |
| `LANGFUSE_HOST` | URL del servidor LangFuse | `https://langfuse.test.arba.gov.ar` |

El handler usa `langfuse.langchain.CallbackHandler` (langfuse SDK 4.x). Las env vars ya estan configuradas en el Helm chart (`values.yaml`).

### Ver traces

1. Abrir https://langfuse.test.arba.gov.ar
2. Ir al proyecto LangChain
3. Cada query genera traces con los callbacks de LangChain

## Resultados de evaluación

Evaluación sobre **47 PDFs** de órdenes de compra reales, con
**Qwen-Flash** como LLM y **Qwen3-Embedding-0.6B** como embedding.

| Modo | Consultas | Errores | Lat. promedio |
|------|-----------|---------|--------------|
| simple | 15 | 0 ✅ | 14,073ms |
| multi-query | 15 | 0 ✅ | 9,624ms |
| agent | 15 | 0 ✅ | 9,281ms |
| chat | 15 | 0 ✅ | 7,387ms |

**LangFuse:** Sesión `eval-773e8206` en [dashboard](https://langfuse.test.arba.gov.ar).

### Mejora vs Qwen-Thinking

Comparando contra la evaluación inicial con Qwen-Thinking:

| Modo | Qwen-Thinking | Qwen-Flash | Mejora |
|------|--------------|------------|--------|
| simple | 40,319ms (0 err) | 14,073ms (0 err) | **2.8x** |
| multi-query | 59,935ms (0 err) | 9,624ms (0 err) | **6.2x** |
| agent | 31,108ms (13 err) | 9,281ms (0 err) | **3.3x + sin fallos** |
| chat | 26ms (15 err — roto) | 7,387ms (0 err) | **Ahora funcional** |

> Con Qwen-Thinking, el modo `chat` respondía con 26ms pero **no recuperaba contexto**
> (15 errores = preguntas sin respuesta real). Con Qwen-Flash, los 4 modos funcionan
> sin errores y con latencias predecibles.

## Notas tecnicas

**Lazy Qdrant init:** El servidor arranca sin esperar a Qdrant. El vector store se carga en el primer `POST /query` o `POST /reindex`. Esto evita que el pod crashee si Qdrant no esta disponible al iniciar.

**Custom embeddings:** Se usa `VLLMEmbeddings` (httpx directo a vLLM) en vez de `langchain_openai.OpenAIEmbeddings`, porque esta ultima se cuelga con el endpoint de embeddings de vLLM. Mas simple y confiable.

**Embedding API base:** Se agrega `/v1/embeddings` al endpoint de vLLM porque el servidor espera rutas estilo OpenAI (`/v1/embeddings`), no la raíz.

## Diferencia con los otros PoCs

| Aspecto | LightRAG | MS GraphRAG | LlamaIndex | **LangChain + LangGraph** |
|---------|----------|-------------|------------|--------------------------|
| Enfoque | Knowledge Graph | Entity extraction | Query routing | **Pipelines flexibles + agentes** |
| WebUI | Si (React) | No | No | **No (solo API)** |
| Modos de query | local/global/hybrid | local/global/drift | simple/subquestion/chat | **simple/multi-query/agent/chat** |
| Agente autonomo | No | No | No | **Si (LangGraph StateGraph)** |
| Multi-query | No | No | No | **Si (MultiQueryRetriever)** |
| Chat con memoria | No | No | Si | **Si** |
| Flexibilidad | Baja | Baja | Media | **Muy alta** |
| Complejidad de setup | Baja | Media | Media | **Alta** |
| Vector store | Qdrant | LanceDB | Qdrant | **Qdrant** |
| Indexacion | Automatica | Manual | Manual (/reindex) | **Manual (/reindex)** |

## Referencias oficiales

- [Vector store retriever](https://python.langchain.com/docs/how_to/vectorstore_retriever/) — `as_retriever()` para QdrantVectorStore (modo simple)
- [MultiQueryRetriever](https://python.langchain.com/docs/how_to/MultiQueryRetriever/) — generación de query variations (modo multi-query)
- [LangGraph Agent Tutorial](https://langchain-ai.github.io/langgraph/tutorials/agent/) — StateGraph con tool binding (modo agent)
- [Chat with vector DB docs](https://python.langchain.com/docs/how_to/chat_vector_db_docs/) — retrieve + chat history (modo chat)
- [LangChain Qdrant integration](https://python.langchain.com/docs/integrations/vectorstores/qdrant/) — documentación oficial del vector store
- [LangFuse + LangChain](https://langfuse.com/docs/integrations/langchain) — tracing con CallbackHandler

## Undeploy

```bash
./undeploy.sh langchain
```
