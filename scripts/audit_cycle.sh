#!/usr/bin/env bash
# Pré-voo de auditoria: gates, higiene e snapshot de métricas.
# Uso: bash scripts/audit_cycle.sh
set -uo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

TS="$(date -u +%Y%m%dT%H%M%SZ)"
OUT="reports/audit"
mkdir -p "$OUT"
STATUS="$OUT/.status-$TS"
: > "$STATUS"

run() {
  local name="$1"; shift
  echo "[audit] $name ..."
  if "$@" > "$OUT/${name}.log" 2>&1; then
    echo "$name ok" >> "$STATUS"
    echo "[audit]   ok"
  else
    echo "$name fail" >> "$STATUS"
    echo "[audit]   FALHOU (ver $OUT/${name}.log)"
  fi
}

run ruff        uv run --no-sync ruff check src tests scripts
run mypy        uv run --no-sync mypy src
run pytest      uv run --no-sync pytest -m "not bigquery" --cov=src/previsao_leitos --cov-report=term
run constraints uv run --no-sync python scripts/check_constraints.py
run pip_audit   uv run --no-sync pip-audit
run uv_frozen   uv sync --frozen --dry-run
run hygiene     uv run --no-sync python scripts/run_hygiene_rs.py --max-year 2024
run hygiene25   uv run --no-sync python scripts/run_hygiene_rs.py --max-year 2025
run backtest    uv run --no-sync previsao-leitos backtest \
  --panel-path data/processed/rs_modeling_panel_v3_2025.parquet \
  --target uti_adulto --folds 2024-2025 --eval-max-week 44 \
  --models gbdt_agaci,persistencia --no-report --run-id audit_smoke

if [ -f reports/runs/audit_smoke/backtest_summary.csv ]; then
  cp reports/runs/audit_smoke/backtest_summary.csv "$OUT/metrics-$TS.csv"
fi
if [ -f reports/runs/audit_smoke/backtest_per_year.csv ]; then
  cp reports/runs/audit_smoke/backtest_per_year.csv "$OUT/metrics_per_year-$TS.csv"
fi

uv run --no-sync python - "$STATUS" "$OUT/preflight-$TS.json" <<'PY'
import json
import pathlib
import subprocess
import sys

status_path = pathlib.Path(sys.argv[1])
out_path = pathlib.Path(sys.argv[2])
gates = dict(line.split() for line in status_path.read_text().splitlines() if line.strip())
sha = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
payload = {"schema": "audit.preflight.v1", "git_sha": sha, "gates": gates}
out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False))
print(f"[audit] preflight: {out_path}")
print(f"[audit] gates: {gates}")
PY

rm -f "$STATUS"

echo
echo "[audit] Próximo passo (read-only):"
echo "  agy --model gemini-4-neon-high --effort high --mode plan --sandbox \\"
echo "    --add-dir . --print \"\$(cat docs/audit/PROMPT.md)\""
