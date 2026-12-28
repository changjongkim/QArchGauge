set -e
: "${REPO_ROOT:?source setup_env.sh first}"
S=$REPO_ROOT/script_example/09_mechanism_replacement
"$QARCHGAUGE_PY" "$S/replacement.py"
