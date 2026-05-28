FROM python:3.12-slim

RUN pip install --no-cache-dir \
    langchain \
    langchain-community \
    langchain-openai \
    langgraph \
    langchain-qdrant \
    langfuse \
    fastapi \
    uvicorn \
    python-multipart \
    httpx \
    qdrant-client

COPY server.py /app/server.py
WORKDIR /app
VOLUME ["/app/data"]
EXPOSE 8000
CMD ["uvicorn", "server:app", "--host", "0.0.0.0", "--port", "8000"]
