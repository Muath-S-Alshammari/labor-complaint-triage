# syntax=docker/dockerfile:1

# Both stages use the same base so the venv's python symlink resolves in the runtime stage.
FROM python:3.12-slim-trixie AS builder

COPY --from=ghcr.io/astral-sh/uv:0.13.5@sha256:32a7bb39b496babbd997b0a39a4d66c126bdaf5661b302bf6f06abda8deca6ff /uv /bin/

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=0

WORKDIR /app

COPY pyproject.toml uv.lock ./
# The package is not installed: the runtime stage puts src/ on PYTHONPATH, so no build is needed.
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --locked --no-dev --group serve --no-install-project

# Commit hashes on the Hub, so a later push to a model repo cannot change this image.
ARG CATEGORY_REPO=Muath-S-Alshammari/labor-complaint-triage-arabert-category
ARG CATEGORY_REVISION=12e0efb5151aa99ac6882bf402d1d40cfbcc945c
ARG URGENCY_REPO=Muath-S-Alshammari/labor-complaint-triage-arabert-urgency
ARG URGENCY_REVISION=261f6ec4c23739f09ff4ec1ac7af340c1d1f0742

# hf leaves download metadata in <local-dir>/.cache; it is not needed at runtime.
RUN /app/.venv/bin/hf download "$CATEGORY_REPO" \
        config.json model.safetensors tokenizer.json tokenizer_config.json \
        --revision "$CATEGORY_REVISION" --local-dir /app/models/arabert_category \
    && /app/.venv/bin/hf download "$URGENCY_REPO" \
        config.json model.safetensors tokenizer.json tokenizer_config.json \
        --revision "$URGENCY_REVISION" --local-dir /app/models/arabert_urgency \
    && rm -rf /app/models/*/.cache


FROM python:3.12-slim-trixie

RUN useradd --system --create-home --uid 10001 app

WORKDIR /app

COPY --from=builder /app/.venv /app/.venv
COPY --from=builder /app/models /app/models
COPY src /app/src
COPY results/selective.json /app/results/selective.json

# The predictor reads models/ and results/selective.json relative to /app.
ENV PATH="/app/.venv/bin:$PATH" \
    PYTHONPATH=/app/src \
    PYTHONUNBUFFERED=1 \
    HF_HUB_OFFLINE=1

USER 10001

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=120s --start-interval=3s --retries=3 \
    CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=4)"]

CMD ["uvicorn", "complaint_triage.api:create_default_app", "--factory", "--host", "0.0.0.0", "--port", "8000"]
