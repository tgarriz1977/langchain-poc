# LangChain + LangGraph PoC — Contexto para el modelo

## Proyecto

PoC de LangChain + LangGraph con 4 modos de consulta (simple, multi-query, agent, chat) sobre cluster RKE2 de ARBA.

URL del repo: https://gitlab.arba.gov.ar/infraestructura/infra-ia/rags/langchain-poc

## Cluster

| Dato | Valor |
|---|---|
| Tipo | RKE2 v1.31.8 |
| Nodos | 18 (3 cp, 3 infra, 11 workers + 1 cicd) |
| API | `https://10.16.21.80:6443` |
| Kubeconfig | via VM `10.16.21.11` (SSH: `tgarriz`) |
| SA del user | `lector-sa` (solo lectura) |
| VPN | `~/.local/bin/vpn-arba` |

## Servicios que usa

| Servicio | URL interna |
|---|---|
| **vLLM (embeddings)** | `qwen-embedding-svc.vllm:8000` |
| **Qdrant** | `qdrant-service.rag-system:6333` |
| **Docling** | `docling.rag-system:5001` |
| **ARBA LLM** | `https://apillm.test.arba.gov.ar` |

## Stack

| Componente | Detalle |
|---|---|
| **LLM** | `Arba/Qwen-Thinking` via OpenAI-compatible API |
| **Embeddings** | `Qwen/Qwen3-Embedding-0.6B` (1024d) via vLLM |
| **Vector store** | Qdrant — coleccion `langchain-poc` (aislada de otros PoCs) |
| **PDFs** | Docling para conversion PDF→MD |

## Estructura del repo

```
langchain-poc/
├── AGENTS.md
├── README.md
├── deploy.sh / undeploy.sh
├── docker/
│   ├── Dockerfile
│   └── server.py       ← FastAPI con 4 modos de query + ingesta + LangGraph agent
└── helm/
    ├── Chart.yaml
    ├── values.yaml
    └── templates/
        ├── _helpers.tpl
        ├── deployment.yaml
        ├── service.yaml
        ├── ingress.yaml
        └── pvc.yaml
```

## Endpoints de la API

| Endpoint | Metodo | Descripcion |
|---|---|---|
| `GET /health` | — | Estado: index cargado? Docling disponible? |
| `POST /ingest` | multipart | Subir PDF/DOCX/TXT/MD. **No indexa aun** |
| `GET /inputs` | — | Listar documentos subidos |
| `POST /reindex` | — | Reconstruir el index en Qdrant desde /inputs |
| `POST /query` | JSON | `{"query":"...","mode":"simple\|multi-query\|agent\|chat"}` |
| `POST /chat` | JSON | `{"message":"..."}` — alias de query mode=chat |

## Flujo tipico

1. Deployar con `./deploy.sh` (agregar `--set ingress.enabled=true`)
2. Subir documentos: `curl -X POST .../ingest -F "file=@docs.pdf"`
3. Indexar: `curl -X POST .../reindex`
4. Consultar: `curl -X POST .../query -d '{"query":"...","mode":"agent"}'`

## Notas importantes

- **No hay WebUI** — solo API REST
- **Coleccion Qdrant**: `langchain-poc` — no se mezcla con otros PoCs
- **Indexacion explicita**: `POST /reindex` (no es automatica)
- **Lazy Qdrant init**: El servidor arranca sin Qdrant; se conecta en el primer query/reindex
- **Custom embeddings**: `VLLMEmbeddings` via httpx directo (bypassa bug de `langchain_openai`)
- **LangGraph agent**: el modo `agent` usa un StateGraph con decision autonomica (decide si buscar docs o responder directamente)
- **MultiQueryRetriever**: el modo `multi-query` genera variaciones de la pregunta para cubrir mas angulos
- **Imagen Docker**: build + push manual al Container Registry de Harbor (`registry.arba.gov.ar/infraestructura/langchain:<tag>`)
- **LangFuse**: tracing activo via `langfuse.langchain.CallbackHandler` (SDK 4.x). Las env vars estan en `values.yaml`. Dashboard: https://langfuse.test.arba.gov.ar
- **Permisos**: no se puede deployar desde esta maquina (lector-sa) — el chart queda listo para aplicar con permisos
