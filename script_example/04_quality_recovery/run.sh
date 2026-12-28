set -e
: "${REPO_ROOT:?source setup_env.sh first}"
S=$REPO_ROOT/script_example/04_quality_recovery
"$QARCHGAUGE_PY" "$S/qaoa_depth.py"
"$QARCHGAUGE_PY" "$S/active_space.py"
"$QARCHGAUGE_PY" "$S/trotter_steps.py"
"$QARCHGAUGE_PY" "$S/cifar_features.py"
"$QARCHGAUGE_PY" "$S/cifar_controls.py"
"$QARCHGAUGE_PY" "$S/cifar_resnet18.py"
