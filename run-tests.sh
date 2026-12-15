#!/bin/sh
# Run the plugin's unittest suite with the Hermes runtime interpreter, checkout and venv on the path.
# Usage: ./run-tests.sh [unittest args, e.g. tests.test_selection]
set -e
cd "$(dirname "$0")"
PY=$(ls -d "$HOME"/.hermes/tools/python-3.14*/bin/python3 | tail -1)
SITE=${HERMES_SITE:-$(ls -d "$HOME"/.hermes/installs/*/environments/*/venv/lib/python3.14/site-packages 2>/dev/null | head -1)}
export PYTHONPATH="$HOME/.hermes/hermes-agent:$SITE"
export PYTHONDONTWRITEBYTECODE=1
# ./run-tests.sh          all tests
# ./run-tests.sh consult  only tests/test_consult.py
PATTERN="test_${1:-*}.py"
exec "$PY" -m unittest discover -v -s tests -p "$PATTERN"
