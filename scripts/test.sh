#!/usr/bin/env bash
# All tests: Python (pytest + Hypothesis), Prolog (plunit) and JavaScript (node --test).
# WSL usually has no Node, so the JavaScript tests use Windows Node (node.exe) when node is missing.
cd "$(dirname "$0")/.." || exit 1
source ~/cs152/app-venv/bin/activate
python -m pytest -q -p no:cacheprovider tests "$@"; py=$?
swipl -g run_tests -t halt prolog/tests.pl; pl=$?
NODE=$(command -v node || command -v node.exe)
if [ -n "$NODE" ]; then
  (cd viewer && "$NODE" --test tests/*.test.js); js=$?
else
  echo "Node not found: run the JavaScript tests on Windows with: cd viewer && npm test"; js=1
fi
exit $(( py || pl || js ))
