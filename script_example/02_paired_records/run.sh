set -e
: "${REPO_ROOT:?source setup_env.sh first}"
S=$REPO_ROOT/script_example/02_paired_records
$QARCHGAUGE_LAUNCH "$QARCHGAUGE_PY" "$S/campaign.py" run
"$QARCHGAUGE_PY" "$S/collect.py"
"$QARCHGAUGE_PY" "$S/native_deadline.py"
