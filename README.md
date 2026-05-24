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

#### Explicacion detallada

**Simple** — Busqueda vectorial directa (RAG clasico via LangChain)

Convierte tu pregunta en un vector (embedding), busca los chunks mas parecidos en Qdrant, y se los pasa al LLM via LangChain `RetrievalQA`.

```
Pregunta → embedding → Qdrant → contexto → LLM → respuesta
```

- *Cuando usarlo:* preguntas concretas donde la respuesta esta en un documento especifico
- *Pros:* rapido, bajo consumo de LLM
- *Contras:* no explora multiples perspectivas

---

**Multi-query** — Variaciones de la pregunta

Usa `MultiQueryRetriever` de LangChain. El LLM genera 3-5 formas distintas de preguntar lo mismo, recupera chunks para cada variante, y combina todos los resultados. Cubre mas angulos de la respuesta.

```
"Que dice sobre impuestos?"
         ↓
   ┌────┴────┐
   ├ "cual es la normativa impositiva?"
   ├ "que menciona sobre tributos?"
   ├ "cuales son las obligaciones fiscales?"
   └──────────────────────────┘
         ↓
    Qdrant busca para cada una
         ↓
    Combina chunks → LLM → respuesta
```

- *Cuando usarlo:* cuando no estas seguro de como formular la pregunta, o cuando un solo query puede omitir informacion relevante
- *Pros:* mejor recall, cubre sinonimos y redacciones alternativas
- *Contras:* 3-5 llamadas a Qdrant por query, un poco mas lento

---

**Agent** — Agente autónomo con LangGraph

Usa LangGraph `StateGraph`. El agente tiene una herramienta (`retrieve_docs`) y **decide por sí mismo** si necesita buscar documentos o si puede responder directamente.

```
Usuario: "que dice el doc 5?"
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

- *Cuando usarlo:* queries donde no sabes si la respuesta esta en los docs o el LLM puede responder de su conocimiento general
- *Pros:* flexible, evita busquedas innecesarias, ciclo de decision autonomo
- *Contras:* mas llamadas al LLM, puede alucinar si decide no buscar

---

**Chat** — Conversacional con memoria

Igual que Simple pero con `ConversationBufferMemory` de LangChain. Mantiene el historial entre turnos.

```
Turno 1: "Que dice sobre el impuesto a las ganancias?"
          → busca chunks + responde + guarda en memoria

Turno 2: "Y como se calcula?"
          → el LLM ya sabe que hablamos de ganancias
          → busca chunks + responde considerando el historial
```

- *Cuando usarlo:* sesiones largas donde queres profundizar sin repetir contexto
- *Pros:* fluido, natural
- *Contras:* memoria en el pod (se pierde al reiniciar)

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
```

## Diferencia con los otros PoCs

| Aspecto | LightRAG | MS GraphRAG | LlamaIndex | **LangChain + LangGraph** |
|---|---|---|---|---|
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

## Undeploy

```bash
./undeploy.sh langchain
```
