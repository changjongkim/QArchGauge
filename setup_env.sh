REPO_ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
export REPO_ROOT
export QARCHGAUGE_ROOT=${QARCHGAUGE_ROOT:-$REPO_ROOT}
if [ -z "${QARCHGAUGE_PY:-}" ]; then
  if [ -x "$QARCHGAUGE_ROOT/ext/venv/bin/python" ]; then
    QARCHGAUGE_PY=$QARCHGAUGE_ROOT/ext/venv/bin/python
  else
    QARCHGAUGE_PY=python3
  fi
fi
export QARCHGAUGE_PY
export QARCHGAUGE_LAUNCH=${QARCHGAUGE_LAUNCH:-srun}
_qarchgauge_path=$REPO_ROOT/qarchgauge_code:$REPO_ROOT/qarchgauge_code/workloads
for _qarchgauge_dir in "$REPO_ROOT"/script_example/*/; do
  _qarchgauge_path=$_qarchgauge_path:${_qarchgauge_dir%/}
done
export PYTHONPATH=$_qarchgauge_path${PYTHONPATH:+:$PYTHONPATH}
unset _qarchgauge_path _qarchgauge_dir
echo "code: $REPO_ROOT/qarchgauge_code"
echo "data root: $QARCHGAUGE_ROOT"
echo "python: $QARCHGAUGE_PY"
