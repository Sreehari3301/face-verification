FROM python:3.11-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir phe fastapi uvicorn pydantic numpy Pillow requests
COPY edge/paillier_protocol.py ./edge/paillier_protocol.py
COPY edge/__init__.py ./edge/__init__.py
COPY server/app.py ./server/app.py
COPY server/__init__.py ./server/__init__.py
COPY server/template_store.py ./server/template_store.py
COPY server/index.html ./server/index.html
COPY server/decision_client.py ./server/decision_client.py
COPY decision/ ./decision/
EXPOSE 8000
CMD ["uvicorn", "server.app:app", "--host", "0.0.0.0", "--port", "8000"]
