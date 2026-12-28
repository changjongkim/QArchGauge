set -e
: "${REPO_ROOT:?source setup_env.sh first}"
S=$REPO_ROOT/script_example/06_physical_diagnosis
"$QARCHGAUGE_PY" "$S/diagnosis.py"
"$QARCHGAUGE_PY" "$S/model_agreement.py"
