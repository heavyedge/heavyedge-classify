# syntax=docker/dockerfile:1
FROM ghcr.io/astral-sh/uv:latest AS uv


FROM python:3.12-slim AS dev
COPY --from=uv /uv /uvx /usr/local/bin/

ENV MPLBACKEND=Agg \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_NO_CACHE_DIR=1 \
    PYTHONDONTWRITEBYTECODE=1

RUN apt-get update \
    && apt-get install -y --no-install-recommends build-essential ca-certificates curl git jq openssl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY . .

ARG IMAGE_CREATED
ARG IMAGE_REVISION
LABEL org.opencontainers.image.created="${IMAGE_CREATED}" \
      org.opencontainers.image.authors="Jisoo Song <jeesoo9595@snu.ac.kr>" \
      org.opencontainers.image.source="https://github.com/heavyedge/heavyedge-classify" \
      org.opencontainers.image.revision="${IMAGE_REVISION}" \
      org.opencontainers.image.licenses="MIT" \
      org.opencontainers.image.title="HeavyEdge Classify (dev)" \
      org.opencontainers.image.description="Python 3.12 development and MLXP GPU test environment for heavyedge-classify."
