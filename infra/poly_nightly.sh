#!/usr/bin/env bash
set -euo pipefail

project_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$project_root"

python="${VENV_PYTHON:-.venv/bin/python3.11}"
exec "$python" infra/run_poly.py
