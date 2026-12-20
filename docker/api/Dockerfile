FROM python:3.12-slim

WORKDIR /app

COPY pyproject.toml ./
COPY src/mlops/__init__.py src/mlops/pipeline.py src/mlops/api.py ./src/mlops/
RUN --mount=type=cache,target=/root/.cache/pip \
    --mount=type=cache,id=mlops-hw-api-py312,target=/wheels \
    if [ -n "$(ls -A /wheels)" ]; then \
        python -m pip install --no-index --find-links=/wheels ".[api]"; \
    else \
        python -m pip install ".[api]"; \
    fi

EXPOSE 8000
CMD ["python", "-m", "uvicorn", "mlops.api:app", "--host", "0.0.0.0", "--port", "8000"]
