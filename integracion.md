# Integración LangChain + LangGraph con Open WebUI

## 1. Descripción de la integración

Open WebUI es un frontend de chat auto-hosteado (comparable a una interfaz tipo ChatGPT) que permite conectar múltiples backends de LLM. El LangChain PoC expone una API REST con 4 modos de consulta RAG (simple, multi-query, agent, chat) pero **no** es compatible directamente con OpenAI, por lo que no puede conectarse como un "proveedor" estándar de Open WebUI.

La integración requiere un adaptador (bridge/middleware) que traduzca entre:

- **Open WebUI** → espera un endpoint compatible con la API de OpenAI (`/v1/chat/completions`)
- **LangChain PoC** → expone endpoints propietarios (`POST /query`, `POST /chat`)

Hay 4 estrategias posibles para lograr la integración, listadas de menor a mayor complejidad:

| Estrategia | Descripción | Complejidad |
|---|---|---|
| **A. OpenAI-compatible wrapper** | Agregar `/v1/chat/completions` al server.py | ★☆☆ |
| **B. Pipeline de Open WebUI** | Middleware Python nativo de Open WebUI | ★★☆ |
| **C. Tool/Function personalizada** | Plugin Python dentro de Open WebUI | ★★☆ |
| **D. MCP Server** | Model Context Protocol como puente universal | ★★★ |

Este documento se enfoca en la **Estrategia A** (wrapper OpenAI-compatible) por ser la más directa y la que preserva mejor las capacidades del PoC (modos RAG, citas, LangGraph). Las alternativas se discuten en la sección 7.

---

## 2. Endpoints necesarios

### 2.1 Endpoint mínimo: `POST /v1/chat/completions`

Open WebUI necesita al menos este endpoint para funcionar como proveedor. Es el equivalente funcional de `POST /query` y `POST /chat` pero en formato OpenAI.

```python
@router.post("/v1/chat/completions")
async def chat_completions(req: OpenAIRequest):
    # 1. Extraer query del último mensaje del array "messages"
    # 2. Detectar modo (por defecto "agent" o "chat" según configuración)
    # 3. Llamar la lógica RAG interna
    # 4. Devolver respuesta en formato OpenAI ChatCompletion
    ...
```

### 2.2 Endpoints recomendados para integración completa

| Endpoint | Propósito | ¿Obligatorio? |
|---|---|---|
| `GET /v1/models` | Listar modelos/disponibilidad | Sí (requerido por Open WebUI) |
| `POST /v1/chat/completions` | Consulta principal con streaming y no-streaming | Sí |
| `POST /v1/embeddings` | Si Open WebUI necesita embeddings propios | Opcional |
| `POST /ingest` | Subir documentos desde Open WebUI | Sí (ya existe) |
| `POST /reindex` | Refrescar índice vectorial | Sí (ya existe) |
| `GET /health` | Health check | Sí (ya existe) |

### 2.3 Modelo ideal del endpoint de chat

```json
{
  "model": "langchain-poc:agent",
  "messages": [
    {"role": "system", "content": "Eres un asistente RAG..."},
    {"role": "user", "content": "¿Qué dice la normativa sobre X?"}
  ],
  "temperature": 0.0,
  "stream": true,
  "metadata": {
    "mode": "agent"
  }
}
```

El modo RAG (simple / multi-query / agent / chat) se puede determinar por:

1. El nombre del modelo: `langchain-poc:simple`, `langchain-poc:agent`, etc.
2. Un campo en `metadata` o `user` del request
3. Un parámetro en la configuración del proveedor en Open WebUI

---

## 3. Formato request/response

### 3.1 Request de Open WebUI a nuestro adaptador

Open WebUI envía peticiones en formato estándar OpenAI Chat Completions.

```json
{
  "model": "langchain-poc:agent",
  "messages": [
    {
      "role": "system",
      "content": "Eres un asistente de inteligencia artificial que responde preguntas basadas en documentos oficiales. Responde en español."
    },
    {
      "role": "user",
      "content": "¿Cuáles son los requisitos para la declaración jurada?"
    }
  ],
  "stream": true,
  "temperature": 0.0,
  "max_tokens": 2048
}
```

### 3.2 Traducción interna a LangChain PoC

El adaptador extrae:
- `query` = último mensaje del array `messages`
- `mode` = del nombre del modelo (ej: `langchain-poc:agent` → modo agent)

Luego llama al endpoint interno o directamente a la lógica:

```python
# Internamente, en lugar de HTTP, se llama la función Python:
response = _agent_query("¿Cuáles son los requisitos...")
```

### 3.3 Response no-streaming (sync)

OpenAI ChatCompletion format:

```json
{
  "id": "chatcmpl-abc123",
  "object": "chat.completion",
  "created": 1712345678,
  "model": "langchain-poc:agent",
  "choices": [
    {
      "index": 0,
      "message": {
        "role": "assistant",
        "content": "Los requisitos para la declaración jurada son:\n\n1. Presentar el formulario DDJJ-01\n2. Acompañar la documentación respaldatoria\n3. Firmar electrónicamente...\n\n**Fuentes:**\n- Manual de Procedimientos (pág. 15)\n- Resolución N° 123/2024"
      },
      "finish_reason": "stop"
    }
  ],
  "usage": {
    "prompt_tokens": 450,
    "completion_tokens": 120,
    "total_tokens": 570
  }
}
```

### 3.4 Response streaming

Cada chunk sigue el formato SSE de OpenAI:

```
data: {"id":"chatcmpl-abc123","object":"chat.completion.chunk","created":1712345678,"model":"langchain-poc:agent","choices":[{"index":0,"delta":{"role":"assistant","content":""},"finish_reason":null}]}

data: {"id":"chatcmpl-abc123","object":"chat.completion.chunk","created":1712345678,"model":"langchain-poc:agent","choices":[{"index":0,"delta":{"content":"Los"},"finish_reason":null}]}

data: {"id":"chatcmpl-abc123","object":"chat.completion.chunk","created":1712345678,"model":"langchain-poc:agent","choices":[{"index":0,"delta":{"content":" requisitos"},"finish_reason":null}]}

...

data: {"id":"chatcmpl-abc123","object":"chat.completion.chunk","created":1712345678,"model":"langchain-poc:agent","choices":[{"index":0,"delta":{"content":"3."},"finish_reason":"stop"}]}

data: [DONE]
```

**Streaming especial con citas:** Las citas deben inyectarse al final de la respuesta o en un chunk metadata. Open WebUI no tiene un mecanismo nativo para citas por streaming, pero se pueden incluir como texto formateado en el contenido (ej: `[1]`, `[2]`) o como bloques de cita.

### 3.5 Response de ingesta

Open WebUI no tiene un endpoint nativo de ingesta de documentos a un RAG externo. Habría que:

1. **Opción A (simple):** Agregar una herramienta personalizada (Custom Function) en Open WebUI que llame `POST /ingest` y `POST /reindex`
2. **Opción B (avanzada):** Implementar un endpoint `/v1/files` compatible con la API de OpenAI (file upload) y mapearlo a `/ingest`

```json
// Request a /ingest (desde una Function de Open WebUI)
POST /ingest
Content-Type: multipart/form-data
file: @documento.pdf

// Response
{
  "status": "ok",
  "file": "documento.pdf",
  "action": "converted"
}
```

---

## 4. Citas

### 4.1 Estado actual en el PoC

El PoC actual devuelve `sources` como parte del response model solo en modo `simple` y `multi-query`:

```python
class QueryResponse(BaseModel):
    answer: str
    mode: str
    sources: list[str] = []  # ← solo simple y multi-query lo llenan
```

- **Modo simple:** `sources` se llena con `d.metadata.get("source", "")`
- **Modo multi-query:** igual
- **Modo agent:** `sources` siempre vacío (`[]`)
- **Modo chat:** `sources` siempre vacío (`[]`)

### 4.2 Propuesta para citas en la integración

Para que Open WebUI pueda mostrar citas, se necesita:

#### a) Enriquecer metadata durante la ingesta

Cada chunk debe incluir metadata completa:
- `source` — nombre del archivo original
- `page` — número de página (si aplica)
- `section` — sección o encabezado
- `chunk_id` — identificador único del chunk

```python
# Ejemplo de metadata enriquecida
chunk.metadata = {
    "source": "manual_procedimientos.pdf",
    "page": 15,
    "section": "Requisitos Generales",
    "chunk_id": "manual_15_3",
}
```

#### b) Incluir citas en el texto de respuesta

Formato recomendado: usar marcadores inline con referencia al final:

```
Según el Manual de Procedimientos, los requisitos incluyen la presentación del formulario DDJJ-01[1].

**Fuentes:**
[1] Manual de Procedimientos, pág. 15 — manual_procedimientos.pdf
[2] Resolución N° 123/2024, Art. 5 — resolucion_123_2024.pdf
```

Esto se puede hacer modificando el prompt del sistema para que el LLM cite usando `[N]` y luego agregar la sección de fuentes al final.

#### c) Streaming con citas

Durante streaming, las citas pueden enviarse de dos formas:

1. **Inline en el texto:** el LLM genera `según el documento[1]` durante el stream
2. **Chunk final de metadata:** al terminar el stream, se envía un chunk con el campo `citations`

```python
# Chunk metadata final (no-estándar OpenAI, pero Open WebUI lo ignora)
data: {"id":"...","object":"chat.completion.chunk","created":...,"model":"langchain-poc:agent","choices":[{"index":0,"delta":{"citations": [...], "content": "\n\n**Fuentes:**\n[1]..."},"finish_reason":"stop"}]}
```

#### d) Modificaciones necesarias en el PoC

| Archivo | Cambio |
|---|---|
| `server.py` — `index_documents()` | Preservar metadata de archivo (source, página) en cada chunk |
| `server.py` — `_simple_query`, `_multi_query` | Incluir citas formateadas en la respuesta, no solo en el campo sources |
| `server.py` — `_agent_query`, `_chat_query` | Agregar extracción de sources de los documentos recuperados |
| Prompt del sistema | Instruir al LLM a citar usando formato `[N]` y listar fuentes al final |

### 4.3 Visualización en Open WebUI

Open WebUI muestra el contenido del mensaje del asistente tal cual. Si las fuentes se incluyen como texto markdown al final de la respuesta, aparecerán renderizadas correctamente.

No hay un panel nativo de "citations" en Open WebUI para RAG externo (eso es parte del RAG interno de Open WebUI). Pero se puede simular con:

- Bloques de cita markdown: `> **Fuente:** manual.pdf — pág. 15`
- Lista numerada al final del mensaje (como se muestra arriba)
- Links clickeables a los documentos si están servidos por otro medio

---

## 5. Following questions

### 5.1 Estado actual

El PoC **no genera preguntas de seguimiento** en ningún modo actualmente. Solo responde la consulta.

### 5.2 Propuesta para integrar following questions

Hay dos enfoques complementarios:

#### a) Following questions generadas por el LLM (server-side)

Modificar el prompt para que, además de responder, el LLM genere 2-3 preguntas relacionadas:

```python
prompt = f"""Answer based on the context. At the end, suggest 2-3 related follow-up questions.

Context:
{context}

Question: {query}

Answer (in Spanish):

Follow-up questions:"""
```

Esto produce:

```
La normativa establece que...

**Preguntas relacionadas:**
1. ¿Cuáles son las excepciones a esta regla?
2. ¿Qué documentación adicional se requiere?
3. ¿Cómo se actualiza esta normativa?
```

#### b) Following questions en Open WebUI (client-side)

Open WebUI tiene un mecanismo nativo de "Suggested Questions" cuando se usa con su RAG interno. Para RAG externo, habría que implementarlo como:

- Una **Tool/Function** que analice la última respuesta y genere sugerencias
- O confiar en que el LLM las genere inline (opción a)

#### c) Implementación recomendada

La opción más simple y robusta es que el **propio LLM genere las following questions como parte de la respuesta**. Esto funciona con cualquier modo (simple, multi-query, agent, chat) sin cambios en el frontend.

Si se quiere integración nativa con el UI de Open WebUI (mostrar las preguntas como botones clickeables), se necesita:

1. Separar las following questions en un campo estructurado del response
2. Adaptar el frontend de Open WebUI (no recomendado — requiere fork)

---

## 6. Desafíos

### 6.1 Falta de endpoint OpenAI-compatible

**Problema:** Open WebUI necesita `POST /v1/chat/completions`. El PoC tiene `POST /query` y `POST /chat` con formato propio.

**Solución:** Agregar un endpoint wrapper que traduzca el formato OpenAI a las funciones internas del PoC. Es código adicional pero la lógica RAG se reutiliza.

### 6.2 Streaming

**Problema:** Los modos actuales del PoC (`_simple_query`, `_agent_query`, etc.) son síncronos y devuelven toda la respuesta de una vez. Open WebUI espera streaming SSE.

**Solución:** Migrar a streaming usando `StreamingChatOpenAI` de LangChain y un generator asíncrono que emita chunks SSE. El modo agent con LangGraph es particularmente complejo porque el grafo ejecuta múltiples pasos antes de generar texto.

```python
from langchain_openai import ChatOpenAI

# En lugar de:
llm = ChatOpenAI(...)
response = llm.invoke(prompt)

# Usar:
llm = ChatOpenAI(streaming=True)
async for chunk in llm.astream(prompt):
    yield f"data: {chunk.json()}\n\n"
```

### 6.3 Citas en modo agent y chat

**Problema:** Los modos `agent` y `chat` no preservan las fuentes. El agente LangGraph decide si recuperar documentos, pero la respuesta final no referencia los chunks específicos.

**Solución:** Modificar el grafo LangGraph para que el mensaje final incluya las fuentes recuperadas. Agregar un nodo de post-procesamiento que adjunte las citas.

```python
class AgentState(TypedDict):
    messages: Annotated[Sequence, add_messages]
    sources: list[str]  # ← nuevo campo
```

### 6.4 Ingesta desde Open WebUI

**Problema:** Open WebUI no tiene un mecanismo estándar para subir documentos a un RAG externo. El upload de archivos de Open WebUI alimenta su propio RAG interno (basado en Chroma/llama.cpp), no el del PoC.

**Solución:** Crear una **Custom Function** (Tool) en Open WebUI que haga POST a `/ingest` y `/reindex` del PoC. Esto permite que el usuario suba archivos desde el chat.

### 6.5 Sesiones y memoria

**Problema:** El modo `chat` del PoC usa `ConversationBufferMemory` en memoria del pod. Open WebUI también mantiene su propio historial de conversación. Hay duplicación de estado.

**Solución:** 

- **Opción A:** Desactivar la memoria del PoC en modo chat y pasar el historial completo desde Open WebUI en cada request (campo `messages`). El PoC reconstruye el contexto desde el array de mensajes.
- **Opción B:** Usar el modo `agent` como modo por defecto desde Open WebUI, que no necesita memoria de sesión.

### 6.6 LangGraph + streaming síncrono

**Problema:** El StateGraph de LangGraph es síncrono. El agente primero decide si recuperar, llama a la herramienta, y luego genera la respuesta. Esto no es compatible con streaming real — el usuario no ve nada hasta que el agente termina todo el ciclo.

**Solución:** 

1. **Primera fase (parcial):** Usar `astream_events` de LangGraph para emitir eventos a medida que ocurren (tool calls, thinking, etc.)
2. **Segunda fase (completa):** Implementar un protocolo de streaming con eventos del grafo

```python
# Streaming de eventos del grafo LangGraph
async for event in graph.astream_events(input, version="v2"):
    kind = event["event"]
    if kind == "on_chat_model_stream":
        content = event["data"]["chunk"].content
        if content:
            yield f"data: {json.dumps({'choices':[{'delta':{'content':content}}]})}\n\n"
```

### 6.7 Modelo "único" vs. múltiples modos

**Problema:** Open WebUI espera seleccionar un modelo (ej: `gpt-4`, `qwen2.5`). El PoC tiene un solo LLM pero 4 modos de consulta RAG.

**Solución:** Exponer cada modo como un modelo diferente:

- `langchain-poc:simple` → modo simple
- `langchain-poc:multi-query` → modo multi-query
- `langchain-poc:agent` → modo agent (recomendado como default)
- `langchain-poc:chat` → modo chat

Esto se logra en `GET /v1/models` listando 4 modelos, y en `POST /v1/chat/completions` parseando el nombre para determinar el modo.

---

## 7. Alternativas

### 7.1 Estrategia A: OpenAI-compatible wrapper (⭐ RECOMENDADA)

Agregar endpoints `/v1/models` y `/v1/chat/completions` al `server.py` actual.

**Ventajas:**
- Mínimo código adicional (~150 líneas)
- Reutiliza toda la lógica RAG existente
- Open WebUI se conecta como a cualquier proveedor OpenAI
- Streaming posible con `astream` de LangChain
- Las citas se incluyen en el texto del mensaje

**Desventajas:**
- Requiere modificar el PoC (nuevo endpoint)
- El streaming en modo agent requiere trabajo extra (LangGraph async)
- La ingesta sigue siendo externa (no integrada en Open WebUI)

**Implementación:**

```python
# En server.py — agregar estos imports y rutas

from pydantic import BaseModel
from typing import Optional, List
import time
import uuid

class ChatMessage(BaseModel):
    role: str
    content: str

class ChatCompletionRequest(BaseModel):
    model: str = "langchain-poc:agent"
    messages: List[ChatMessage]
    temperature: float = 0.0
    max_tokens: int = 2048
    stream: bool = False

@app.post("/v1/chat/completions")
async def v1_chat_completions(req: ChatCompletionRequest):
    # Extraer modo del nombre del modelo
    mode_map = {
        "langchain-poc:simple": "simple",
        "langchain-poc:multi-query": "multi-query",
        "langchain-poc:agent": "agent",
        "langchain-poc:chat": "chat",
    }
    mode = mode_map.get(req.model, "agent")
    
    # Extraer query del último mensaje del usuario
    query = ""
    for msg in reversed(req.messages):
        if msg.role == "user":
            query = msg.content
            break
    
    if not query:
        raise HTTPException(400, "No user message found")
    
    if req.stream:
        return StreamingResponse(
            stream_response(query, mode),
            media_type="text/event-stream",
        )
    
    # No-streaming
    result = await run_query(query, mode)
    
    return {
        "id": f"chatcmpl-{uuid.uuid4().hex[:12]}",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": req.model,
        "choices": [{
            "index": 0,
            "message": {"role": "assistant", "content": result["answer"]},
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
        ]
    }
```

### 7.2 Estrategia B: Pipeline de Open WebUI

Open WebUI soporta **Pipelines** (anteriormente "middleware plugins") que pueden transformar requests/responses.

**Ventajas:**
- Sin modificar el PoC — el pipeline corre en Open WebUI
- Puede traducir formatos, agregar citas, gestionar sesiones

**Desventajas:**
- No resuelve el streaming (el PoC igual no stremea)
- El pipeline actúa como proxy, añadiendo latencia
- Mayor complejidad de deploy (requiere el servidor de Pipelines)

**Arquitectura:**

```
Usuario → Open WebUI → Pipeline → LangChain PoC
                           ↓
                    Traduce OpenAI → /query
                    Traduce /query → OpenAI
```

### 7.3 Estrategia C: Tool/Function personalizada

Open WebUI permite **Custom Functions** (Python) que se ejecutan como herramientas del LLM.

**Ventajas:**
- Útil específicamente para **ingesta** (subir documentos desde el chat)
- Sin cambios en el PoC

**Desventajas:**
- No sirve como backend principal de chat (las tools son invocaciones puntuales, no reemplazan al proveedor)
- La experiencia de chat principal sigue siendo el LLM base de Open WebUI, no el RAG del PoC

**Ejemplo de Function para ingesta:**

```python
"""
Title: Ingestar documento en LangChain RAG
Description: Sube un documento al RAG de LangChain y lo reindexa.
"""

import requests
from pydantic import BaseModel, Field

class Tools:
    class Valves(BaseModel):
        LANGCHAIN_URL: str = Field(default="https://langchain.test.arba.gov.ar")

    class UserValves(BaseModel):
        pass

    async def ingest_document(self, file_url: str, file_name: str, __event_emitter__) -> str:
        """Sube un documento al RAG de LangChain"""
        # Descargar el archivo desde Open WebUI y enviarlo a /ingest
        ...
        # Llamar /reindex
        ...
        return "Documento indexado correctamente"
```

### 7.4 Estrategia D: MCP Server

Model Context Protocol (MCP) es un protocolo estándar para conectar LLMs con herramientas y datos externos. Open WebUI soporta MCP como cliente.

**Ventajas:**
- Protocolo estandarizado y futuro-proof
- Open WebUI tiene integración nativa con MCP
- Separación clara entre frontend y backend

**Desventajas:**
- Mayor complejidad de implementación
- El PoC no fue diseñado para MCP
- Requiere un servidor MCP aparte o modificar el PoC

**Implementación:**

```
Open WebUI (MCP Client)
    │
    ▼
MCP Server (nuevo servicio)
    │
    ├── Tool: query_rag(query, mode) → Llama /query del PoC
    ├── Tool: ingest_document(file) → Llama /ingest + /reindex
    └── Resource: document_list → GET /inputs
```

---

## Resumen de recomendaciones

| Prioridad | Acción | Impacto |
|---|---|---|
| 🔴 **Crítica** | Agregar endpoint `POST /v1/chat/completions` | Permite conectar Open WebUI como proveedor |
| 🟡 **Alta** | Agregar `GET /v1/models` con 4 modelos (uno por modo) | Open WebUI lista los modos disponibles |
| 🟡 **Alta** | Implementar streaming en los modos RAG | Mejora UX; esperado por Open WebUI |
| 🟢 **Media** | Enriquecer metadata de chunks (source, page, section) | Citas precisas en todos los modos |
| 🟢 **Media** | Agregar campo `sources` al modo agent y chat | Consistencia entre modos |
| 🟢 **Media** | Incluir following questions en el prompt del sistema | Preguntas de seguimiento sin cambios en frontend |
| 🔵 **Baja** | Crear Tool/Function en Open WebUI para ingesta | Ingesta de documentos desde el chat |
| 🔵 **Baja** | Migrar a MCP Server | Estandarización futura |

### Flujo de integración recomendado (orden de implementación)

```
1. GET /v1/models → Open WebUI descubre el proveedor
2. POST /v1/chat/completions (no-streaming) → Consultas básicas funcionan
3. Streaming en /v1/chat/completions → Experiencia fluida
4. Citas en metadata + prompt → Respuestas con fuentes verificables
5. Following questions en prompt → Preguntas de seguimiento automáticas
6. Tool/Function de ingesta → Subida de documentos desde Open WebUI
7. MCP Server (opcional) → Estandarización a largo plazo
```

---

## Referencias

- [Open WebUI Documentation](https://docs.openwebui.com/)
- [Open WebUI OpenAI API Compatibility](https://docs.openwebui.com/getting-started/env-configuration#openai-api)
- [Open WebUI Pipelines](https://docs.openwebui.com/pipelines/)
- [Open WebUI Functions/Tools](https://docs.openwebui.com/features/plugin/)
- [MCP Specification](https://modelcontextprotocol.io/)
- [LangChain OpenAI Streaming](https://python.langchain.com/docs/how_to/streaming/)
- [LangGraph Streaming](https://langchain-ai.github.io/langgraph/how-tos/streaming/)
