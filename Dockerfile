# Imagen base ligera con Python 3.10 (buena para TF 2.15)
FROM tensorflow/tensorflow:2.15.0

# Ajustes para contenedores y menos ruido de TF
ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    TF_CPP_MIN_LOG_LEVEL=2

# Directorio de trabajo
WORKDIR /app

# Dependencias mínimas del sistema
RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates \
    && rm -rf /var/lib/apt/lists/*

# Instala dependencias de Python
COPY requirements.txt .
RUN pip install --upgrade pip && pip install -r requirements.txt \
    && pip uninstall -y keras keras-nightly keras-cv keras-nlp || true

# Copia el resto del proyecto (incluye app.py y el .h5)
COPY . .

# Ejecuta con gunicorn respetando $PORT que pone la plataforma
CMD bash -lc 'gunicorn -w 2 -k gthread -b 0.0.0.0:${PORT:-7860} app:app'
