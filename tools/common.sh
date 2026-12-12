# shared settings for the tools/*.sh helpers (sourced, not executed)
ROLL=fa23-bcs-054
KAGGLE="${KAGGLE_BIN:-kaggle}"
PY="${PYTHON_BIN:-python3}"
if [ -z "${KAGGLE_USERNAME:-}" ] && [ -f "$HOME/.kaggle/kaggle.json" ]; then
  KAGGLE_USERNAME=$("$PY" -c 'import json,os; print(json.load(open(os.path.expanduser("~/.kaggle/kaggle.json")))["username"])')
fi
: "${KAGGLE_USERNAME:?export KAGGLE_USERNAME=<your kaggle username> (or save ~/.kaggle/kaggle.json)}"
BATCH_DS="$KAGGLE_USERNAME/$ROLL-batch"
CKPT_DS="$KAGGLE_USERNAME/$ROLL-checkpoint"
