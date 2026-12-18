#!/bin/sh
# Run the plugin's unittest suite with the running gateway's venv interpreter and the Hermes checkout.
# (Newer Hermes refuses the bare store Python with an injected PYTHONPATH.)
# Usage: ./run-tests.sh          all tests
#        ./run-tests.sh consult  only tests/test_consult.py
set -e
cd "$(dirname "$0")"
SITE=${HERMES_SITE:-$(grep -ohE "/home/[^ ]*site-packages" /proc/$(pgrep -f "hermes.*gateway" | head -1)/maps | sort -u | head -1)}
PY="${SITE%/lib/*}/bin/python"
export PYTHONPATH="$HOME/.hermes/hermes-agent"
export PYTHONDONTWRITEBYTECODE=1
PATTERN="test_${1:-*}.py"
exec "$PY" -m unittest discover -v -s tests -p "$PATTERN"
