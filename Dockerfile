FROM python:3.10-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1
ENV TF_CPP_MIN_LOG_LEVEL=2

WORKDIR /app

RUN sed -i 's|http://deb.debian.org|https://deb.debian.org|g' /etc/apt/sources.list.d/debian.sources \
    && apt-get update \
    && apt-get install -y --no-install-recommends \
        libgl1 \
        libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

COPY backend/requirements.txt /app/backend/requirements.txt

RUN pip install --no-cache-dir -r backend/requirements.txt

COPY backend/ /app/backend/
COPY frontend/ /app/frontend/
COPY gradcam_utils.py /app/gradcam_utils.py

RUN mkdir -p /app/mobilenetv2_results \
    /app/baseline_cnn_results \
    /app/resnet50_results

COPY mobilenetv2_results/mobilenetv2_final_model.keras /app/mobilenetv2_results/
COPY baseline_cnn_results/baseline_cnn_final.keras /app/baseline_cnn_results/
COPY resnet50_results/resnet50_final_model.keras /app/resnet50_results/

EXPOSE 8000

CMD ["sh", "-c", "uvicorn backend.main:app --host 0.0.0.0 --port ${PORT:-8000}"]
