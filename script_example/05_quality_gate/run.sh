set -e
: "${REPO_ROOT:?source setup_env.sh first}"
S=$REPO_ROOT/script_example/05_quality_gate
"$QARCHGAUGE_PY" "$S/quality_gate.py"
