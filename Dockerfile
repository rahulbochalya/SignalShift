FROM python:3.12-slim
WORKDIR /app
RUN pip install --no-cache-dir fastapi==0.141.1 uvicorn==0.52.1 "psycopg[binary]==3.2.9"
COPY drift.py api.py transfer.json ./
RUN mkdir /state && chown 65534 /state
ENV DRIFT_DB=/state/drift.sqlite3
USER 65534
EXPOSE 8000
CMD ["uvicorn","api:app","--no-access-log","--host","0.0.0.0","--port","8000"]
