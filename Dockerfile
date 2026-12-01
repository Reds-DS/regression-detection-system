# Email classifier: eval runner, report and CI gate as a command-line image.
# The model server (Ollama) runs in its own container; see compose.yaml.
#
#   docker build -t email-classifier .                 # runtime image
#   docker build --target test -t email-classifier:test .   # runs the unit tests during the build

ARG PYTHON_VERSION=3.12
ARG UV_VERSION=0.9.18

# uv is only needed at build time: the stages mount its binary instead of copying it into the image.
FROM ghcr.io/astral-sh/uv:${UV_VERSION} AS uv

# ---- base: Python, dependencies and project files -------------------------------------------
FROM python:${PYTHON_VERSION}-slim AS base

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UV_PYTHON_DOWNLOADS=never \
    UV_LINK_MODE=copy \
    UV_COMPILE_BYTECODE=1 \
    PATH="/app/.venv/bin:${PATH}"

WORKDIR /app

# Dependencies first, from the lock file: this layer stays cached when only code or prompts change.
# --locked fails the build if uv.lock is out of date with pyproject.toml.
COPY pyproject.toml uv.lock .python-version ./
RUN --mount=from=uv,source=/uv,target=/bin/uv \
    --mount=type=cache,target=/root/.cache/uv \
    uv sync --locked --no-dev --no-install-project

# Code paths are resolved relative to the package (email_classifier/../prompts, ../evals/...),
# so the folder layout under /app must match the repository.
COPY email_classifier/ email_classifier/
COPY prompts/ prompts/
COPY evals/datasets/ evals/datasets/
COPY evals/baseline.yaml evals/baseline.yaml

# ---- test: runs the unit tests; the build fails if a test fails ------------------------------
FROM base AS test
RUN --mount=from=uv,source=/uv,target=/bin/uv \
    --mount=type=cache,target=/root/.cache/uv \
    uv sync --locked --no-install-project   # adds the dev group (pytest)
COPY tests/ tests/
RUN python -m pytest -q -p no:cacheprovider

# ---- runtime: the default (last) stage --------------------------------------------------------
FROM base AS runtime

# Run as a normal user. UID 1000 matches the first user on most Linux hosts, so files written
# to bind mounts (results, reports) belong to that user.
ARG APP_UID=1000
RUN useradd --uid "${APP_UID}" --create-home app \
    && mkdir -p evals/results evals/reports \
    && chown -R app:app /app/evals
USER app

# Address of the Ollama server. The compose service is called "ollama"; override it to use
# another server, e.g. http://host.docker.internal:11434 for Ollama on the host computer.
ENV OLLAMA_HOST=http://ollama:11434

# Usage: docker run ... email-classifier <module> [options]
#   email_classifier.evaluate --concurrency 4
#   email_classifier.report --yes
#   email_classifier.ci --run ... --baseline ...
ENTRYPOINT ["python", "-m"]
CMD ["email_classifier.evaluate"]
