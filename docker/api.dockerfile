FROM python:3.11-slim

WORKDIR /app
COPY api/requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY api/main.py .

EXPOSE 9696
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "9696"]
