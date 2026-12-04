# CPU-only image: PyTorch comes from the CPU wheel index, so no CUDA libraries.
# Build:  docker build -t custody-watch:cpu .
# Demo:   docker run --rm custody-watch:cpu            (synthetic lab, no weights/video)
# The image bundles Ultralytics, which is AGPL-3.0 (see README, "Deployment").
FROM python:3.12-slim AS wheel

# Build only the project's own wheel (local source), so the final stage can install
# with --only-binary :all: and no setup script from a package index ever runs.
RUN pip install --no-cache-dir --only-binary :all: hatchling==1.33.0
WORKDIR /build
COPY pyproject.toml README.md LICENSE ./
COPY src ./src
COPY tests/fixtures/multicamera/two-cameras ./tests/fixtures/multicamera/two-cameras
RUN pip wheel --no-cache-dir --no-deps --no-build-isolation -w /wheels .

FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONIOENCODING=utf-8 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_ONLY_BINARY=:all:

# OpenCV (pulled in by the project and by Ultralytics) needs these shared libraries.
# torch/torchvision come from the CPU wheel index first, so the project's Ultralytics
# dependency finds them already satisfied. docker/constraints.txt pins every
# third-party package to the versions this image was verified with.
COPY docker/constraints.txt /tmp/constraints.txt
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 \
    && apt-get clean \
    && find /var/lib/apt/lists -type f -delete \
    && pip install -c /tmp/constraints.txt torch torchvision \
        --index-url https://download.pytorch.org/whl/cpu

COPY --from=wheel /wheels /wheels

# Unprivileged user. /data is the working directory and the only writable volume:
# journal (--journal-dir), terminal archive and replay/evaluate outputs go under it
# (replay and evaluate refuse an --output outside the working directory).
RUN pip install -c /tmp/constraints.txt /wheels/*.whl \
    && find /wheels /tmp/constraints.txt -delete \
    && useradd --system --uid 10001 --create-home --shell /usr/sbin/nologin custody \
    && mkdir /data \
    && chown custody:custody /data
USER custody
WORKDIR /data
VOLUME /data

# Secrets (CUSTODY_WATCH_TOKEN, webhook secret) are passed at run time with -e or
# --env-file, never baked into the image.
EXPOSE 8765 8766

# Liveness probe on GET /healthz of whichever server runs in the container.
# Defaults to the demo lab (loopback, port 8766). For `serve` set
# CUSTODY_WATCH_HEALTH_URL, e.g. https://127.0.0.1:8765/healthz (TLS is required off
# loopback; the probe does not verify the certificate because it only talks to itself).
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD ["python", "-c", "import os,ssl,sys,urllib.request as u; url=os.environ.get('CUSTODY_WATCH_HEALTH_URL','http://127.0.0.1:8766/healthz'); ctx=ssl._create_unverified_context() if url.startswith('https') else None; sys.exit(0 if u.urlopen(url,timeout=4,context=ctx).status==200 else 1)"]

ENTRYPOINT ["custody-watch"]
CMD ["demo"]
