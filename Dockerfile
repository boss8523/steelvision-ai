FROM python:3.12-slim
WORKDIR /app
ENV HOST=0.0.0.0 PORT=8000 PYTHONUNBUFFERED=1
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY app.py .
COPY web web
COPY models models
USER 10001
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s CMD python -c "from urllib.request import urlopen; urlopen('http://127.0.0.1:8000/health', timeout=4)"
CMD ["python", "app.py"]