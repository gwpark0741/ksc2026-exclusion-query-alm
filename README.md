# Analyzing Exclusion-Query Conditioning in Audio Language Models and Improving It with Counterfactual Data Training

Code for the KSC 2026 paper (in Korean):
**오디오 언어모델의 제외형 질문 조건 반영 분석과 반사실적 데이터 학습을 통한 개선**,
Korea Software Congress (KSC) 2026, KIISE.

Gwangwoong Park, Doeun Jeong, Minjeong Kim, Yoonseok Oh, Youngwoo Cho, Du-Seong Chang. Sogang University.

## Overview

An exclusion question asks an audio language model whether any sound other than a named sound `t`
is audible. Each clean track is asked twice: once with its own name `t` (answer No) and once with a
swapped name `t'` (answer Yes). A pair is correct only when both answers are correct (pair
accuracy, PA).

- Five models reach 5.2-56.2% PA.
- The hidden states of the Qwen models still separate target-absent tracks from clean tracks
  (probe AUROC 0.90-0.92).
- LoRA fine-tuning on counterfactual pairs with silence and mixture examples raises PA to
  75.4-84.5% (83.5-84.5% for the Qwen models), with no significant drop in MMAU accuracy.

## Installation

```bash
git clone https://github.com/gwpark0741/ksc2026-exclusion-query-alm.git
cd ksc2026-exclusion-query-alm
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
export PYTHONPATH=$PWD/src
```

Tested with Python 3.12.3, PyTorch 2.10.0 and CUDA 12.8. Gemma 3n and Phi-4-multimodal each need a
separate environment with a different `transformers` version:

```bash
pip install -r requirements.txt && pip install transformers==4.57.6 timm                 # Gemma 3n
pip install -r requirements.txt && pip install transformers==4.48.2 torchvision backoff  # Phi-4-multimodal
```

In these environments, run `scripts/reproduce_gemma.sh`, or `scripts/reproduce_table2.sh` with
`MODELS=gemma-3n-e4b` or `MODELS=phi-4-multimodal`.

Training used four NVIDIA RTX A5000 GPUs for Qwen2.5-Omni-3B and -7B, and one NVIDIA A100 80 GB GPU
for Qwen3-Omni-30B-A3B and Gemma 3n.

## Models

| Name in this README | Checkpoint | Config |
|---|---|---|
| Qwen2.5-Omni-3B | [Qwen/Qwen2.5-Omni-3B](https://huggingface.co/Qwen/Qwen2.5-Omni-3B) | `configs/qwen2.5-omni-3b.yaml` |
| Qwen2.5-Omni-7B | [Qwen/Qwen2.5-Omni-7B](https://huggingface.co/Qwen/Qwen2.5-Omni-7B) | `configs/qwen2.5-omni-7b.yaml` |
| Qwen3-Omni-30B-A3B | [Qwen/Qwen3-Omni-30B-A3B-Instruct](https://huggingface.co/Qwen/Qwen3-Omni-30B-A3B-Instruct) | `configs/qwen3-omni-30b-a3b.yaml` |
| Gemma 3n E4B | [google/gemma-3n-E4B-it](https://huggingface.co/google/gemma-3n-E4B-it) | `configs/gemma-3n-e4b.yaml` |
| Phi-4-multimodal | [microsoft/Phi-4-multimodal-instruct](https://huggingface.co/microsoft/Phi-4-multimodal-instruct) | `configs/phi-4-multimodal.yaml` |

## Data

See [data/README.md](data/README.md).

- The annotation of the real test tracks and the question items built on it are available from the
  authors on request. The scripts expect them in `data/eval/`.
- The separated evaluation audio is not redistributed.
- Part of the synthetic training pool comes from an internal sound-effects library and cannot be
  released. The pool format and the public sources are documented, so the pipeline can be run on
  another pool.

## Usage

All entry points take `--help`. Model settings are in `configs/*.yaml`. Each script in `scripts/`
holds the exact commands for one result; set `AUDIO_DIR`, `POOL` and `WORK` first.

**Build training rows and synthetic evaluation sets** (`scripts/build_data.sh`)

```bash
python -m exq.build_train_rows --pool pool.jsonl --out work/rows   # CF and proposed rows, seeds 0-2
python -m exq.build_mix_stimuli --pool pool.jsonl --out work/mix
python -m exq.build_eval_items --pool pool.jsonl --alarm-names alarm_names.txt --out work/items
```

**Train**

```bash
torchrun --nproc_per_node 4 -m exq.train --config configs/qwen2.5-omni-7b.yaml \
  --rows work/rows/proposed_s0.json --seed 0 --out work/adapters/qwen2.5-omni-7b/proposed-s0
torchrun --nproc_per_node 1 -m exq.train --config configs/qwen3-omni-30b-a3b.yaml \
  --rows work/rows/proposed_s0.json --seed 0 --out work/adapters/qwen3-omni-30b-a3b/proposed-s0
python -m exq.train_gemma --config configs/gemma-3n-e4b.yaml \
  --rows work/rows/proposed_s0.json --seed 0 --out work/adapters/gemma-3n-e4b/proposed-s0
```

**Evaluate**

```bash
python -m exq.evaluate --config configs/qwen2.5-omni-7b.yaml --items data/eval/real_pair_items.jsonl \
  --audio-dir $AUDIO_DIR [--adapter ADAPTER] --out scores.jsonl          # question items
python -m exq.evaluate --config configs/qwen2.5-omni-7b.yaml --tracks data/eval/real_test_tracks.jsonl \
  --audio-dir $AUDIO_DIR [--adapter ADAPTER] --out tracks.jsonl          # one score per real track
python -m exq.summarize --items data/eval/real_pair_items.jsonl data/eval/real_test_tracks.jsonl \
  --scores seed0.jsonl seed1.jsonl seed2.jsonl --out summary.json
python -m exq.mmau prepare --data work/mmau
python -m exq.mmau run --data work/mmau --config configs/qwen2.5-omni-7b.yaml \
  [--adapter ADAPTER] --out mmau.jsonl
```

The answer score is `z = logit(Yes) - logit(No)` at the first answer token, computed in fp32 from
the final hidden state. The answer is Yes when `z > 0`.

**Analysis** (Qwen2.5-Omni-7B unless noted; `scripts/reproduce_analysis.sh`)

```bash
python -m exq.analysis.extract_hidden --config configs/qwen2.5-omni-7b.yaml --audio-dir $AUDIO_DIR --out hidden.npz
python -m exq.analysis.probe hidden.npz --out probe.json                   # linear probing
python -m exq.analysis.knockout --config configs/qwen2.5-omni-7b.yaml --audio-dir $AUDIO_DIR --out knockout/
python -m exq.analysis.contribution --config configs/qwen2.5-omni-7b.yaml --audio-dir $AUDIO_DIR --out contribution.json
```

## Results

Numbers from the paper, also in [results/paper_results.json](results/paper_results.json). Trained
values are means over seeds 0, 1 and 2.

**Table 2.** Zero-shot pair accuracy (%) by question type (`scripts/reproduce_table2.sh`).

| Model | Exclusion | Existence |
|---|---|---|
| Qwen2.5-Omni-3B | 5.2 | 62.1 |
| Qwen2.5-Omni-7B | 24.8 | 71.2 |
| Qwen3-Omni-30B-A3B | 56.2 | 84.5 |
| Gemma 3n E4B | 6.7 | 42.7 |
| Phi-4-multimodal | 26.2 | 39.5 |

**Table 3.** Accuracy (%) by audio composition for Qwen2.5-Omni-3B, Qwen2.5-Omni-7B and
Qwen3-Omni-30B-A3B (`scripts/reproduce_table3.sh`). ZS: zero-shot. CF: counterfactual examples
only. Proposed: counterfactual, silence and mixture examples. `s_t` is the sound of `t`, `s_t̄` a
sound of another type. The first three rows have answer Yes, the next two answer No.

| Audio | 3B ZS | 3B CF | 3B Proposed | 7B ZS | 7B CF | 7B Proposed | 30B ZS | 30B CF | 30B Proposed |
|---|---|---|---|---|---|---|---|---|---|
| s_t̄ (real) | 12.4 | 82.0 | 80.5 | 23.0 | 77.0 | 80.2 | 85.8 | 81.7 | 82.9 |
| s_t + s_t̄ (synthetic) | 12.5 | 45.6 | 89.7 | 50.0 | 63.6 | 95.6 | 94.2 | 78.6 | 96.7 |
| s_t + s_t̄ (real) | 19.4 | 28.7 | 44.2 | 24.0 | 30.7 | 49.9 | 86.8 | 40.8 | 57.6 |
| s_t (real) | 96.8 | 87.9 | 85.0 | 96.4 | 88.2 | 86.8 | 60.9 | 90.8 | 85.6 |
| Silence (synthetic) | 100 | 57.5 | 100 | 100 | 85.7 | 100 | 100 | 94.7 | 100 |
| PA | 5.2 | 86.4 | 83.5 | 24.8 | 85.4 | 83.9 | 56.2 | 89.3 | 84.5 |
| MMAU | 69.5 | 71.6 | 71.1 | 72.2 | 72.9 | 73.1 | 78.5 | 78.4 | 77.7 |

**Figure 3.** Zero-shot → Proposed. (a) Alarm/scream miss rate (%), 18 synthetic clips × 2
conditions, n = 36 (`scripts/reproduce_figure3.sh`; Gemma 3n: `scripts/reproduce_gemma.sh`).
(b) Target-absent detection AUROC on real separated tracks (`scripts/reproduce_table3.sh`).

| Model | (a) Miss rate | (b) AUROC |
|---|---|---|
| Qwen2.5-Omni-3B | 100 → 0 | 0.70 → 0.92 |
| Qwen2.5-Omni-7B | 100 → 4.6 | 0.80 → 0.92 |
| Qwen3-Omni-30B-A3B | 25 → 0 | 0.81 → 0.92 |
| Gemma 3n E4B | 97.2 → 30.6 | – |

**Sections 3.4 and 5.4** (`scripts/reproduce_analysis.sh`)

- Best-layer probe AUROC is 0.92 / 0.90 / 0.92 (3B / 7B / 30B), against an output-score AUROC of
  0.70 / 0.80 / 0.81.
- In Qwen2.5-Omni-7B, blocking attention to the condition tokens in layers 10-18 lowers the swap
  AUROC from 0.95 to 0.86 for the existence question and from 0.83 to 0.59 for the exclusion
  question.
- The condition contribution in layers 10-18 is 4.6% before training and 7.2-8.4% after.

## Citation

```bibtex
@inproceedings{park2026exclusion,
  title     = {Analyzing Exclusion-Query Conditioning in Audio Language Models and Improving It with Counterfactual Data Training},
  author    = {Park, Gwangwoong and Jeong, Doeun and Kim, Minjeong and Oh, Yoonseok and Cho, Youngwoo and Chang, Du-Seong},
  booktitle = {Proceedings of the Korea Software Congress (KSC) 2026},
  publisher = {Korean Institute of Information Scientists and Engineers (KIISE)},
  year      = {2026},
  note      = {In Korean. Original title: 오디오 언어모델의 제외형 질문 조건 반영 분석과 반사실적 데이터 학습을 통한 개선}
}
```

## License

The code is released under the [MIT License](LICENSE). Datasets and model weights keep their own
licenses (see [data/README.md](data/README.md)); MMAU test-mini is CC BY-NC 4.0.

## Acknowledgements

This work was supported by the AI-Centered University program (RS-2026-0-00036, 50%) and the
Practical AI Talent Development Program for the Multimodal AI Agent Era (RS-2025-25441313, 50%) of
the Ministry of Science and ICT (MSIT) and the Institute of Information & Communications Technology
Planning & Evaluation (IITP), Korea, in 2026.
