# Shared base image for End-to-End Real-World Disease Model Benchmark (DMB-E2E) Harbor tasks.
# Extends dmb-base:latest with live scientific data/literature retrieval packages and updated dmb package.
FROM dmb-base:latest

RUN pip install --no-cache-dir \
    "requests>=2.32" \
    "httpx>=0.27" \
    "beautifulsoup4>=4.12" \
    "lxml>=5.2" \
    "pypdf>=5.0" \
    "openpyxl>=3.1"

# Refresh installed dmb package without copying benchmark README spoilers into the agent image
WORKDIR /opt/dmb
COPY pyproject.toml LICENSE /opt/dmb/
COPY dmb /opt/dmb/dmb
RUN printf '# dmb\n' > /opt/dmb/README.md && \
    pip install --no-deps -e /opt/dmb

# Clean workspace for bare-question end-to-end tasks (no pre-staged /app/data)
WORKDIR /app
RUN rm -rf /app/data && mkdir -p /app/data_collected /app/model /app/output
