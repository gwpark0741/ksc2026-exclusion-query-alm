# Shared settings, sourced by the other scripts. Set AUDIO_DIR, POOL and WORK in the environment.
# Run the scripts from the repository root, e.g. AUDIO_DIR=... bash scripts/reproduce_table2.sh
set -euo pipefail
export PYTHONPATH="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/src${PYTHONPATH:+:$PYTHONPATH}"
AUDIO_DIR=${AUDIO_DIR:-}    # directory with <sample_id>.wav real tracks (evaluation and analysis)
POOL=${POOL:-}            # synthetic pool manifest (needed for training and synthetic rows)
WORK=${WORK:-work}        # outputs
EVAL=data/eval
QWEN="qwen2.5-omni-3b qwen2.5-omni-7b qwen3-omni-30b-a3b"
gpus() { case $1 in qwen3*) echo 1;; *) echo 4;; esac; }
