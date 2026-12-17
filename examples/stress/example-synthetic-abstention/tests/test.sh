#!/usr/bin/env bash
set -euo pipefail
python3 -m dmb.harbor_adapter \
  --mode stress \
  --tests-dir /tests \
  --output-dir /app/output \
  --workspace-dir /app \
  --logs-dir /logs/verifier \
  --primary-metric quality_gated
