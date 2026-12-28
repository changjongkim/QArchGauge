set -e
: "${REPO_ROOT:?source setup_env.sh first}"
W=$REPO_ROOT/qarchgauge_code/workloads
$QARCHGAUGE_LAUNCH -n 2 --ntasks-per-node=2 "$QARCHGAUGE_PY" "$W/distributed_statevector.py" --qubits 24
$QARCHGAUGE_LAUNCH -n 64 --ntasks-per-node=4 "$QARCHGAUGE_PY" "$W/distributed_statevector.py" --qubits 36 --transfer-workspace-mib 256 --memory-reserve-mib 2048
