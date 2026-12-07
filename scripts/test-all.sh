#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"

# The repo's scripts shebang python3, so the gate
# calls python3 too: a bare `python` names no
# interpreter on systems without that alias, and
# the gate then fails before running any check.
(cd "$ROOT" && PYTHONPATH=src python3 -m unittest discover -s tests -v \
  && PYTHONPATH=src python3 -m gravion_trainner.cli --help >/dev/null)

python3 -m compileall -q "$ROOT/src"
python3 scripts/syntax-checks.py "$ROOT"
python3 scripts/scan-secrets.py "$ROOT"
