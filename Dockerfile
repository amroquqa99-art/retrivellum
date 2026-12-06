FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    RETRIVELLUM_OFFLINE=true \
    RETRIVELLUM_ALLOW_PAID_INFERENCE=false \
    RETRIVELLUM_REDACT_SECRETS=true

RUN pip install --no-cache-dir uv

WORKDIR /app
COPY pyproject.toml uv.lock README.md LICENSE ./
COPY src ./src

RUN uv pip install --system --no-cache . \
    && useradd --create-home --shell /bin/sh retrivellum \
    && mkdir -p /workspace && chown -R retrivellum:retrivellum /workspace

USER retrivellum
WORKDIR /workspace

ENTRYPOINT ["retrivellum"]
CMD ["--help"]
