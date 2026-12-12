# syntax=docker/dockerfile:1.7
# Multi-stage production container for laya-as-judge (`laya-judge serve`)
# Build examples:
#   docker build -t laya-as-judge:1.3.0 .
#   docker build --build-arg EXTRAS=server,torch -t laya-as-judge:1.3.0-torch .

FROM python:3.12-slim AS builder

ARG EXTRAS=server

ENV PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_NO_CACHE_DIR=1 \
    PYTHONDONTWRITEBYTECODE=1

WORKDIR /build

RUN python -m venv /opt/venv
ENV PATH="/opt/venv/bin:${PATH}"

COPY pyproject.toml README.md LICENSE ./
COPY laya_as_judge ./laya_as_judge

RUN pip install --upgrade pip setuptools wheel \
    && pip install ".[${EXTRAS}]"


FROM python:3.12-slim AS runtime

LABEL org.opencontainers.image.title="laya-as-judge" \
      org.opencontainers.image.description="Air-gapped Governed Decision, Judge & Gateway Routing Control Plane (zero output tokens)" \
      org.opencontainers.image.version="1.3.0" \
      org.opencontainers.image.licenses="Apache-2.0" \
      org.opencontainers.image.source="https://github.com/radeksixi/laya-as-judge"

ENV PATH="/opt/venv/bin:${PATH}" \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    LAYA_PROFILE=emulator \
    LAYA_HOST=0.0.0.0 \
    LAYA_PORT=8000 \
    LAYA_AUDIT_POLICY=on_high_stakes \
    LAYA_MAX_CONCURRENCY=16 \
    LAYA_TIER1_URL="" \
    LAYA_TIER2_URL="" \
    LAYA_RULES_FILE="" \
    LAYA_AUDIT_LOG="" \
    HF_HOME=/var/cache/laya/huggingface

RUN groupadd --gid 10001 --system laya \
    && useradd --uid 10001 --gid 10001 --system --create-home --home-dir /var/lib/laya --shell /usr/sbin/nologin laya \
    && mkdir -p /app /var/cache/laya/huggingface /var/log/laya /etc/laya/rules \
    && chown -R laya:laya /app /var/lib/laya /var/cache/laya /var/log/laya /etc/laya

COPY --from=builder --chown=laya:laya /opt/venv /opt/venv

WORKDIR /app
USER laya

# 8000: HTTP control plane (/v1/decisions, /v1/judge, /v1/judged-decision, /v1/route/*, /health, /metrics)
# 50051: Optional gRPC sidecar (Envoy ext_proc / ext_authz / agentgateway ExtMCP)
EXPOSE 8000 50051

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD python -c "import os, urllib.request; port = os.environ.get('LAYA_PORT', '8000'); urllib.request.urlopen(f'http://127.0.0.1:{port}/health', timeout=3).read()" || exit 1

CMD ["sh", "-c", "set -- laya-judge serve --profile \"${LAYA_PROFILE:-emulator}\" --host \"${LAYA_HOST:-0.0.0.0}\" --port \"${LAYA_PORT:-8000}\" --audit-policy \"${LAYA_AUDIT_POLICY:-on_high_stakes}\" --max-concurrency \"${LAYA_MAX_CONCURRENCY:-16}\"; [ -n \"${LAYA_TIER1_URL:-}\" ] && set -- \"$@\" --tier1-url \"$LAYA_TIER1_URL\"; [ -n \"${LAYA_TIER2_URL:-}\" ] && set -- \"$@\" --tier2-url \"$LAYA_TIER2_URL\"; [ -n \"${LAYA_RULES_FILE:-}\" ] && set -- \"$@\" --rules-file \"$LAYA_RULES_FILE\"; [ -n \"${LAYA_AUDIT_LOG:-}\" ] && set -- \"$@\" --audit-log \"$LAYA_AUDIT_LOG\"; exec \"$@\""]
