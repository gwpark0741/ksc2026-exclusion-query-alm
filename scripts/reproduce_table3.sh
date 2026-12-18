#!/usr/bin/env bash
# Table 3: zero-shot / CF / proposed for Qwen2.5-Omni-3B, Qwen2.5-Omni-7B and Qwen3-Omni-30B-A3B.
# Requires build_data.sh. Rows: real tracks (target-absent, mixed, clean), synthetic mixture,
# synthetic silence, pair accuracy, MMAU test-mini. Also gives Fig. 3b and Sec. 5.4/5.6 AUROCs.
source "$(dirname "$0")/common.sh"
: "${AUDIO_DIR:?set AUDIO_DIR to the directory with <sample_id>.wav tracks}"
python -m exq.mmau prepare --data "$WORK/mmau"
ITEMS="$EVAL/real_pair_items.jsonl $WORK/rows/silence_eval.jsonl $WORK/mix/mix_items.jsonl"
score() {  # $1 model, $2 run name, $3 optional adapter
  local out="$WORK/scores/$1/$2" adapter=${3:+--adapter $3}
  python -m exq.evaluate --config configs/$1.yaml --items $ITEMS --audio-dir "$AUDIO_DIR" $adapter --out "$out/items.jsonl"
  python -m exq.evaluate --config configs/$1.yaml --tracks $EVAL/real_test_tracks.jsonl --audio-dir "$AUDIO_DIR" $adapter --out "$out/tracks.jsonl"
  cat "$out/items.jsonl" "$out/tracks.jsonl" > "$out/all.jsonl"
  python -m exq.mmau run --data "$WORK/mmau" --config configs/$1.yaml $adapter --out "$out/mmau.jsonl"
}
for m in $QWEN; do
  score $m zs
  for set in cf proposed; do
    for s in 0 1 2; do
      torchrun --nproc_per_node $(gpus $m) -m exq.train --config configs/$m.yaml \
        --rows "$WORK/rows/${set}_s$s.json" --seed $s --out "$WORK/adapters/$m/$set-s$s"
      score $m $set-s$s "$WORK/adapters/$m/$set-s$s"
    done
    python -m exq.summarize --items $ITEMS $EVAL/real_test_tracks.jsonl \
      --scores "$WORK"/scores/$m/$set-s{0,1,2}/all.jsonl \
      --out "$WORK/summary/$m/$set.json"
  done
  python -m exq.summarize --items $ITEMS $EVAL/real_test_tracks.jsonl \
    --scores "$WORK/scores/$m/zs/all.jsonl" --out "$WORK/summary/$m/zs.json"
done
