#!/usr/bin/env bash
# Gemma 3n E4B: Fig. 3a row (alarm/scream miss rate) and Sec. 5.2 (pair accuracy 6.7 -> 75.4).
# Run in the Gemma environment (transformers 4.57.6, see README), one GPU.
# Requires build_data.sh with ALARM_NAMES.
source "$(dirname "$0")/common.sh"
: "${AUDIO_DIR:?set AUDIO_DIR to the directory with <sample_id>.wav tracks}"
m=gemma-3n-e4b
ITEMS="$EVAL/real_pair_items.jsonl $WORK/items/alarm_items.jsonl"
python -m exq.evaluate --config configs/$m.yaml --items $ITEMS --prompts Q-ex Q-direct Q-neutral \
  --audio-dir "$AUDIO_DIR" --out "$WORK/scores/$m/zs/items.jsonl"
for s in 0 1 2; do
  python -m exq.train_gemma --config configs/$m.yaml --rows "$WORK/rows/proposed_s$s.json" --seed $s \
    --out "$WORK/adapters/$m/proposed-s$s"
  python -m exq.evaluate --config configs/$m.yaml --items $ITEMS --prompts Q-ex Q-direct Q-neutral \
    --audio-dir "$AUDIO_DIR" --adapter "$WORK/adapters/$m/proposed-s$s" --out "$WORK/scores/$m/proposed-s$s/items.jsonl"
done
python -m exq.summarize --items $ITEMS --scores "$WORK/scores/gemma-3n-e4b/zs/items.jsonl" --out "$WORK/summary/gemma-3n-e4b/zs.json"
python -m exq.summarize --items $ITEMS --scores "$WORK"/scores/gemma-3n-e4b/proposed-s{0,1,2}/items.jsonl \
  --out "$WORK/summary/gemma-3n-e4b/proposed.json"
