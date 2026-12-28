set -e
: "${REPO_ROOT:?source setup_env.sh first}"
S=$REPO_ROOT/script_example/10_hamiltonians
"$QARCHGAUGE_PY" "$S/hamiltonians.py"
