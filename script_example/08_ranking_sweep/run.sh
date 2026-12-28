set -e
: "${REPO_ROOT:?source setup_env.sh first}"
S=$REPO_ROOT/script_example/08_ranking_sweep
"$QARCHGAUGE_PY" "$S/sweep.py"
"$QARCHGAUGE_PY" "$S/summarize.py"
