set -e
: "${REPO_ROOT:?source setup_env.sh first}"
S=$REPO_ROOT/script_example/07_sensitivity
"$QARCHGAUGE_PY" "$S/deadline_tightening.py"
"$QARCHGAUGE_PY" "$S/reliability_contract.py"
"$QARCHGAUGE_PY" "$S/record_sets.py"
"$QARCHGAUGE_PY" "$S/factory_protocol.py"
"$QARCHGAUGE_PY" "$S/overlap.py"
"$QARCHGAUGE_PY" "$S/lane_realization.py"
