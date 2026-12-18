# Shared base image for Disease Model Benchmark (DMB) Harbor tasks.
# Pre-installs the scientific Python + epidemiological modeling stack and the `dmb`
# verifier package so individual task Dockerfiles build in < 5 seconds.
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    git \
    curl \
    ca-certificates \
    ripgrep \
    && rm -rf /var/lib/apt/lists/*

# Scientific + disease modeling toolkit (fast, reproducible pins)
RUN pip install --upgrade pip && pip install \
    "numpy>=1.26,<3" \
    "scipy>=1.12" \
    "pandas>=2.2" \
    "statsmodels>=0.14" \
    "scikit-learn>=1.5" \
    "matplotlib>=3.9" \
    "PyYAML>=6.0" \
    "PuLP>=2.8,<4" \
    "optuna>=4.0" \
    "lmfit>=1.3" \
    "pytest>=8.0"

# Pre-install Node.js, npm, and procps so CLI coding agents (claude-code, codex, gemini-cli)
# skip slow per-trial apt-get downloads during Harbor agent setup.
RUN apt-get update && apt-get install -y --no-install-recommends \
    nodejs \
    npm \
    procps \
    && rm -rf /var/lib/apt/lists/*

# Install the DMB grader package (never copy README.md, truth files, or generators into the agent image)
WORKDIR /opt/dmb
COPY pyproject.toml LICENSE /opt/dmb/
COPY dmb /opt/dmb/dmb
RUN printf '# dmb\n' > /opt/dmb/README.md && \
    mkdir -p /opt/dmb/generators && touch /opt/dmb/generators/__init__.py && \
    pip install --no-deps -e /opt/dmb

WORKDIR /app
RUN mkdir -p /app/data /app/output
