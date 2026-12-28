set -e
: "${REPO_ROOT:?source setup_env.sh first}"
S=$REPO_ROOT/script_example/01_error_sources
"$QARCHGAUGE_PY" "$S/error_sources.py"
