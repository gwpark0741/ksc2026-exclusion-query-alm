#!/usr/bin/env bash
# Fig. 3a: alarm/scream miss rate (18 clips x 2 familiar names) before and after training, Qwen models.
# The Gemma 3n row is in reproduce_gemma.sh. Fig. 3b (target-absent AUROC) is in reproduce_table3.sh.
# Requires build_data.sh with ALARM_NAMES and reproduce_table3.sh adapters.
source "$(dirname "$0")/common.sh"
for m in $QWEN; do
  python -m exq.evaluate --config configs/$m.yaml --items "$WORK/items/alarm_items.jsonl" --out "$WORK/scores/$m/zs/alarm.jsonl"
  for s in 0 1 2; do
    python -m exq.evaluate --config configs/$m.yaml --items "$WORK/items/alarm_items.jsonl" \
      --adapter "$WORK/adapters/$m/proposed-s$s" --out "$WORK/scores/$m/proposed-s$s/alarm.jsonl"
  done
done
for m in $QWEN; do
  python -m exq.summarize --items "$WORK/items/alarm_items.jsonl" --scores "$WORK/scores/$m/zs/alarm.jsonl" --out "$WORK/summary/$m/zs_alarm.json"
  python -m exq.summarize --items "$WORK/items/alarm_items.jsonl" \
    --scores "$WORK"/scores/$m/proposed-s{0,1,2}/alarm.jsonl --out "$WORK/summary/$m/proposed_alarm.json"
done
