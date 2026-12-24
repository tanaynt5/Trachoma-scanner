FROM python:3.11-slim
WORKDIR /app
RUN pip install --no-cache-dir torch torchvision --index-url https://download.pytorch.org/whl/cpu
RUN pip install --no-cache-dir fastapi uvicorn python-multipart pillow
COPY . .
CMD ["sh", "-c", "python trachoma_screener.py serve --host 0.0.0.0 --port ${PORT:-7860}"]