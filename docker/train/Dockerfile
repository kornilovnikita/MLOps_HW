FROM python:3.12-slim

WORKDIR /app

COPY pyproject.toml ./
COPY src/ ./src/
RUN --mount=type=cache,target=/root/.cache/pip \
    --mount=type=cache,id=mlops-hw-py312,target=/wheels \
    if [ -n "$(ls -A /wheels)" ]; then \
        python -m pip install --no-index --find-links=/wheels .; \
    else \
        python -m pip install .; \
    fi

CMD ["python", "-u", "-m", "mlops.train"]
