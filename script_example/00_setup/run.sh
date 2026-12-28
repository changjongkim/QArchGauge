set -e
: "${REPO_ROOT:?source setup_env.sh first}"
S=$REPO_ROOT/script_example/00_setup
python3 -m venv "$QARCHGAUGE_ROOT/ext/venv"
"$QARCHGAUGE_ROOT/ext/venv/bin/pip" install -r "$REPO_ROOT/requirements.txt" -r "$REPO_ROOT/requirements-estimators.txt" -r "$REPO_ROOT/requirements-gpu.txt"
"$QARCHGAUGE_ROOT/ext/venv/bin/python" "$S/prepare_digits.py"
"$QARCHGAUGE_ROOT/ext/venv/bin/python" "$S/prepare_cifar10.py"
