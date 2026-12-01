# The app image: live cameras, review app, alerts (docker-compose.yml runs `retail-shelf-sight run`).
# The build stage installs the locked dependencies and downloads and checks the two models; the final
# image holds only the result, so uv, its download cache and build files stay out of it.
# PyTorch's Linux wheels include CUDA, so the same image runs on an NVIDIA GPU server (compose:
# deploy.resources.reservations.devices) or on CPU.

# Shared by both stages: ffmpeg, and the libraries OpenCV needs to load (Ultralytics installs the
# full opencv-python, not only the headless build).
FROM python:3.12-slim AS base
RUN apt-get update && apt-get install -y --no-install-recommends ffmpeg libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

FROM base AS build
COPY --from=ghcr.io/astral-sh/uv:0.9.11 /uv /usr/local/bin/uv
WORKDIR /app
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy UV_PYTHON_DOWNLOADS=0
# Dependencies first, in their own layer, so code changes don't reinstall them.
RUN --mount=type=cache,target=/root/.cache/uv \
    --mount=type=bind,source=uv.lock,target=uv.lock \
    --mount=type=bind,source=pyproject.toml,target=pyproject.toml \
    uv sync --locked --no-dev --no-install-project
COPY pyproject.toml uv.lock README.md LICENSE ./
COPY src ./src
RUN --mount=type=cache,target=/root/.cache/uv uv sync --locked --no-dev --no-editable
RUN .venv/bin/retail-shelf-sight fetch-models

FROM base
RUN useradd --create-home --uid 1000 app \
    && mkdir -p /app/configs/cameras /data && chown app:app /app /data
WORKDIR /app
COPY --from=build --chown=app:app /app/.venv /app/.venv
COPY --from=build --chown=app:app /app/models /app/models
USER app
# The config and shelf zones are mounted at run time (docker-compose.yml), never baked into the image.
ENV RSS_DATA_DIR=/data RSS_REVIEW_HOST=0.0.0.0 PATH="/app/.venv/bin:$PATH" PYTHONUNBUFFERED=1
EXPOSE 8765
ENTRYPOINT ["retail-shelf-sight"]
CMD ["run"]
