FROM python:3.12-slim

# Versiones pineadas al `pip freeze` de la imagen 0.11 (buildeada 2026-06-15).
# Necesario para reproducibilidad: sin pin, langgraph/langchain-qdrant resuelven a
# 1.1.x (incompatibles con langchain 0.2.16) y el resolver backtrackea sin fin.
RUN pip install --no-cache-dir \
    langchain==0.2.16 \
    langchain-community==0.2.16 \
    langchain-core==0.2.43 \
    langchain-openai==0.1.23 \
    langgraph==0.4.5 \
    langchain-qdrant==0.2.1 \
    langchain-text-splitters==0.2.4 \
    fastapi==0.136.3 \
    uvicorn==0.49.0 \
    python-multipart==0.0.32 \
    httpx==0.28.1 \
    openai==1.109.1 \
    qdrant-client==1.17.1 \
    langfuse==4.7.1

COPY server.py /app/server.py
COPY articulo_lookup.py /app/articulo_lookup.py
COPY fallo_lookup.py /app/fallo_lookup.py
WORKDIR /app
VOLUME ["/app/data"]
EXPOSE 8000
CMD ["uvicorn", "server:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "4"]
