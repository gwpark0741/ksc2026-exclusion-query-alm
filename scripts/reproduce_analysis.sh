#!/usr/bin/env bash
# Sec. 3.4 and 5.4 / Fig. 2(b)(c): linear probes, attention knockout, condition contribution.
# Probes: all three models zero-shot; knockout and contribution: 7B zero-shot and the proposed
# adapters of seeds 0 and 1 (from reproduce_table3.sh).
source "$(dirname "$0")/common.sh"
: "${AUDIO_DIR:?set AUDIO_DIR to the directory with <sample_id>.wav tracks}"
A="$WORK/analysis"
for m in $QWEN; do
  bal=$([[ $m == qwen3* ]] && echo --balanced || true)
  python -m exq.analysis.extract_hidden --config configs/$m.yaml --audio-dir "$AUDIO_DIR" $bal --out "$A/$m/zs_hidden.npz"
  python -m exq.analysis.probe "$A/$m/zs_hidden.npz" --out "$A/$m/zs_probe.json"
done
m=qwen2.5-omni-7b
python -m exq.analysis.knockout --config configs/$m.yaml --audio-dir "$AUDIO_DIR" --question O --out "$A/$m/knockout/zs"
python -m exq.analysis.knockout --config configs/$m.yaml --audio-dir "$AUDIO_DIR" --question T --out "$A/$m/knockout/zs"
python -m exq.analysis.knockout --config configs/$m.yaml --audio-dir "$AUDIO_DIR" --question O --layers none --control --out "$A/$m/knockout/zs-control"
python -m exq.analysis.contribution --config configs/$m.yaml --audio-dir "$AUDIO_DIR" --out "$A/$m/contribution_zs.json"
for s in 0 1; do
  ad="$WORK/adapters/$m/proposed-s$s"
  python -m exq.analysis.extract_hidden --config configs/$m.yaml --adapter "$ad" --audio-dir "$AUDIO_DIR" --out "$A/$m/proposed-s${s}_hidden.npz"
  python -m exq.analysis.probe "$A/$m/proposed-s${s}_hidden.npz" --out "$A/$m/proposed-s${s}_probe.json"
  python -m exq.analysis.knockout --config configs/$m.yaml --adapter "$ad" --audio-dir "$AUDIO_DIR" --layers none mid --control \
    --out "$A/$m/knockout/proposed-s$s"
  python -m exq.analysis.contribution --config configs/$m.yaml --adapter "$ad" --audio-dir "$AUDIO_DIR" --out "$A/$m/contribution_proposed-s$s.json"
done
