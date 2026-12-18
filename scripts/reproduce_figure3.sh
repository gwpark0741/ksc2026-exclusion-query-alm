#!/usr/bin/env bash
# Fig. 3a: alarm/scream miss rate (18 clips x 2 familiar names) before and after training, incl. Gemma 3n
# (Sec. 5.2: Gemma pair accuracy 6.7 -> 75.4). Fig. 3b (target-absent AUROC) is in reproduce_table3.sh.
# Requires build_data.sh with ALARM_NAMES and reproduce_table3.sh adapters.
source "$(dirname "$0")/common.sh"
for m in $QWEN; do
  python -m exq.evaluate --config configs/$m.yaml --items "$WORK/items/alarm_items.jsonl" --out "$WORK/scores/$m/zs/alarm.jsonl"
  for s in 0 1 2; do
    python -m exq.evaluate --config configs/$m.yaml --items "$WORK/items/alarm_items.jsonl" \
      --adapter "$WORK/adapters/$m/proposed-s$s" --out "$WORK/scores/$m/proposed-s$s/alarm.jsonl"
  done
done
# Gemma 3n E4B (transformers 4.57.6 environment, one GPU)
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
for m in $QWEN; do
  python -m exq.summarize --items "$WORK/items/alarm_items.jsonl" --scores "$WORK/scores/$m/zs/alarm.jsonl" --out "$WORK/summary/$m/zs_alarm.json"
  python -m exq.summarize --items "$WORK/items/alarm_items.jsonl" \
    --scores "$WORK"/scores/$m/proposed-s{0,1,2}/alarm.jsonl --out "$WORK/summary/$m/proposed_alarm.json"
done
python -m exq.summarize --items $ITEMS --scores "$WORK/scores/gemma-3n-e4b/zs/items.jsonl" --out "$WORK/summary/gemma-3n-e4b/zs.json"
python -m exq.summarize --items $ITEMS --scores "$WORK"/scores/gemma-3n-e4b/proposed-s{0,1,2}/items.jsonl \
  --out "$WORK/summary/gemma-3n-e4b/proposed.json"
