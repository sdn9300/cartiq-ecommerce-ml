FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

# libgomp1 is required by LightGBM; curl enables container healthchecks
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgomp1 \
    curl \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt pyproject.toml ./
RUN pip install --upgrade pip && pip install -r requirements.txt

COPY .streamlit ./.streamlit
COPY configs ./configs
COPY src ./src
COPY api ./api
COPY app ./app
COPY agent ./agent
COPY reports ./reports

RUN useradd --create-home --shell /bin/bash cartiq \
    && mkdir -p /app/models /app/logs /app/mlruns /app/data \
    && chown -R cartiq:cartiq /app

USER cartiq

EXPOSE 8000 8501

CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
