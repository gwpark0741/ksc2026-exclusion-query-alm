#!/usr/bin/env bash
# Table 2: zero-shot pair accuracy, exclusion (Q-ex) vs existence (Q-direct), 660 real pairs.
# Sec. 3.2 (swap order, best threshold) and Sec. 3.3 (Q-cancel) come from the same summaries.
# Gemma 3n and Phi-4-multimodal need their own environments (see README): run there with
# MODELS=gemma-3n-e4b or MODELS=phi-4-multimodal.
source "$(dirname "$0")/common.sh"
: "${AUDIO_DIR:?set AUDIO_DIR to the directory with <sample_id>.wav tracks}"
for m in ${MODELS:-$QWEN}; do
  python -m exq.evaluate --config configs/$m.yaml --items $EVAL/real_pair_items.jsonl \
    --audio-dir "$AUDIO_DIR" --out "$WORK/scores/$m/zs/pairs.jsonl"
  python -m exq.summarize --items $EVAL/real_pair_items.jsonl --scores "$WORK/scores/$m/zs/pairs.jsonl" \
    --out "$WORK/summary/$m/zs_pairs.json"
done
