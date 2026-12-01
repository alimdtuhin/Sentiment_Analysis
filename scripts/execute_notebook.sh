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
jupyter nbconvert --to notebook --execute notebooks/experiment.ipynb \
  --ExecutePreprocessor.kernel_name=sentiment-project --ExecutePreprocessor.timeout=-1 \
  --output experiment.executed.ipynb --output-dir="$run/reports"
