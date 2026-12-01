#!/bin/bash
set -eu
cd "$(dirname "$0")/.."
source .venv/bin/activate
export SENTIMENT_PROFILE="${SENTIMENT_PROFILE:-mac}"
export SENTIMENT_RUN_ID="${SENTIMENT_RUN_ID:-course-rebuild-01}"
export PYTHONHASHSEED=42
export MPLCONFIGDIR="${TMPDIR:-/tmp}/sentiment-mpl"
export JUPYTER_PATH="$PWD/.venv/share/jupyter"
if [[ -f data/glove.6B.100d.txt ]]; then export GLOVE_DATA="${GLOVE_DATA:-$PWD/data/glove.6B.100d.txt}"; fi
run="${SENTIMENT_RUNS:-$PWD/runs}/$SENTIMENT_PROFILE/$SENTIMENT_RUN_ID"
mkdir -p "$run/reports"
python -m ipykernel install --prefix="$PWD/.venv" --name sentiment-project
python -m pytest -q
bash scripts/execute_notebook.sh
python -m sentiment.verify --run "$run"
python -m sentiment.bundle --run "$run"
python -m scripts.check_demo --run "$run"
python -m scripts.publish_report --run "$run"
