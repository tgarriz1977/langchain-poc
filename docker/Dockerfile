FROM python:3.12-slim

RUN pip install --no-cache-dir \
    langchain==0.2.16 \
    langchain-community==0.2.16 \
    langchain-openai==0.1.23 \
    langgraph \
    langchain-qdrant \
    langchain-text-splitters \
    fastapi \
    uvicorn \
    python-multipart \
    httpx \
    "qdrant-client>=1.16,<1.18" \
    "langfuse>=2.0"

COPY server.py /app/server.py
COPY articulo_lookup.py /app/articulo_lookup.py
COPY fallo_lookup.py /app/fallo_lookup.py
WORKDIR /app
VOLUME ["/app/data"]
EXPOSE 8000
CMD ["uvicorn", "server:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "4"]
