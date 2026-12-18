#!/usr/bin/env bash
# Training rows (CF and proposed, seeds 0-2), synthetic evaluation items and mixture stimuli.
source "$(dirname "$0")/common.sh"
: "${POOL:?set POOL to the synthetic pool manifest}"
python -m exq.build_train_rows --pool "$POOL" --out "$WORK/rows"           # cf_s*.json, proposed_s*.json, silence_eval.jsonl
python -m exq.build_mix_stimuli --pool "$POOL" --out "$WORK/mix"           # mix_items.jsonl
python -m exq.build_eval_items --pool "$POOL" ${ALARM_NAMES:+--alarm-names "$ALARM_NAMES"} --out "$WORK/items"
