#!/usr/bin/env bash
# Preserved equality nightly. Dependencies are installed by make equality_nightly.
set -euo pipefail

project_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$project_root"

python="${VENV_PYTHON:-.venv/bin/python3.11}"
reports_dir="${REPORTS_DIR:-reports}"
report="${DESIGNS_REPORT:-$reports_dir/run_designs.json}"
timeout_s="${DESIGN_TIMEOUT_S:-600}"
max_workers="${DESIGN_MAX_WORKERS:-8}"

echo "Running equality design checks..."
# Still generate the report if the checks fail, then propagate their exit status.
status=0
"$python" infra/run_designs.py \
    --report "$report" \
    --timeout "$timeout_s" \
    --max-workers "$max_workers" || status=$?
"$python" infra/make_designs_html.py --report-dir "$reports_dir"
echo "Reports written to $reports_dir"
exit "$status"
