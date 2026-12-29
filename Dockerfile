# threads: homelab image (CPU). Viewer + upload page + job queue on :8080.
#   docker compose up -d --build
# Models download into the /models volume on first start (~3 GB), then stay cached.

# --- viewer ---------------------------------------------------------------------
FROM node:20-slim AS viewer
WORKDIR /viewer
COPY viewer/package.json viewer/package-lock.json ./
RUN npm ci
COPY viewer/ ./
COPY pipeline/threads_pipeline/prompts.json /pipeline/threads_pipeline/prompts.json
RUN rm -rf public/data/private && npm run build

# --- python wheels (llama.cpp is compiled here) -------------------------------------
FROM python:3.11-slim-bookworm AS wheels
RUN apt-get update && apt-get install -y --no-install-recommends build-essential cmake git && rm -rf /var/lib/apt/lists/*
# Portable x86-64 baseline (Haswell+, e.g. i5-9500T). Set LLAMA_CMAKE_ARGS="-DGGML_NATIVE=ON"
# to tune for the exact CPU you build on, or "-DGGML_NATIVE=OFF" on ARM.
ARG LLAMA_CMAKE_ARGS="-DGGML_NATIVE=OFF -DGGML_AVX=ON -DGGML_AVX2=ON -DGGML_FMA=ON -DGGML_F16C=ON"
ENV CMAKE_ARGS=${LLAMA_CMAKE_ARGS}
COPY pipeline/ /src/pipeline/
RUN pip wheel --no-cache-dir -w /wheels "/src/pipeline[llm,server]"

# --- library-only server: stores and shows results, runs no models -----------------
#   docker compose -f docker-compose.library.yml up -d --build
# For a small public box: conversations are processed elsewhere (browser or
# `threads process --upload`) and only the finished results are sent here.
FROM python:3.11-slim-bookworm AS library
COPY pipeline/ /src/pipeline/
RUN pip install --no-cache-dir --no-deps /src/pipeline \
 && pip install --no-cache-dir "fastapi>=0.110" "uvicorn>=0.29" "python-multipart>=0.0.9" platformdirs requests \
 && rm -rf /src
COPY --from=viewer /viewer/dist /app/viewer
ENV THREADS_VIEWER=/app/viewer PYTHONUNBUFFERED=1
VOLUME ["/data"]
EXPOSE 8080
CMD ["threads", "serve", "--library-only", "--data", "/data", "--port", "8080"]

# --- runtime (full homelab: processing + library; the default target) ---------------
FROM python:3.11-slim-bookworm
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*
COPY --from=wheels /wheels /wheels
RUN pip install --no-cache-dir /wheels/*.whl && rm -rf /wheels
COPY --from=viewer /viewer/dist /app/viewer
ENV THREADS_VIEWER=/app/viewer \
    HF_HOME=/models/hf \
    XDG_CACHE_HOME=/models/cache \
    THREADS_WHISPER=small.en \
    PYTHONUNBUFFERED=1
VOLUME ["/data", "/models"]
EXPOSE 8080
CMD ["sh", "-c", "threads models --whisper \"$THREADS_WHISPER\" && exec threads serve --data /data --port 8080 --whisper \"$THREADS_WHISPER\""]
