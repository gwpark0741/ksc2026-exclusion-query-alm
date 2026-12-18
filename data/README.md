# Data

No audio is stored in this repository. This page lists what was used, what is released, and the
file formats the code expects.

## Real-track annotation (`data/eval/`, available on request)

The human annotation of the real test tracks and the question items built on it are not included
in this repository; they are available from the authors on request. The scripts expect them at:

| File | Rows | Content |
|---|---|---|
| `real_test_tracks.jsonl` | 509 | Real test tracks with the human annotation used in the paper |
| `real_pair_items.jsonl` | 3,978 | Counterfactual question items on the clean real tracks (Table 2, pair accuracy in Table 3) |

`real_test_tracks.jsonl` fields:

| Field | Description |
|---|---|
| `sample_id` | track ID; the audio is expected at `<AUDIO_DIR>/<sample_id>.wav` |
| `clip_id` | source video clip (bootstrap and cross-validation group) |
| `target` | target sound name `t` used in the question |
| `category` | `clean` (220, only `t` is audible), `target_absent` (113, `t` is not audible, another sound is), `mixed` (129, `t` and another sound are audible), `silent` (14, no other sound and `t` not audible; excluded from pair accuracy), `excluded` (33, undetermined; not used) |
| `contamination_votes_yes`, `votes_total`, `unanimous` | three-rater votes on "is a sound other than `t` audible?" |
| `target_audible` | majority answer to "is `t` audible?" |

`real_pair_items.jsonl` fields: `item_id`, `part` (`P1`), `group` (`test_clean`), `sample_id`,
`clip`, `actual` (the track's own name `t`), `target` (name in the question: `t` for `variant` 0,
the swapped name `t'` for variants 1-3), `prompt` (`Q-ex`, `Q-neutral`, `Q-cancel`, `Q-direct`,
`Q-count`; templates in `src/exq/common.py`), `text` (full question), `label` (1 = Yes is correct),
`silent` (target track is silent). The swapped names are the three of twelve fixed names with the
lowest CLAP text similarity to `t` (`python -m exq.build_eval_items --tracks ...` rebuilds the file).

Item `part` codes: `P1` = counterfactual pair items (Table 2 and the pair accuracy of Table 3),
`P3` = alarm/scream check (Fig. 3a).

## Real evaluation audio (not redistributed)

The real tracks are 10.04-s, 16 kHz mono tracks separated from UnAV-100 video clips
([project page](https://unav100.github.io), source audio from YouTube) by text-prompted source
separation, then annotated by three raters. The separated audio is not redistributed. The scripts
read it from `--audio-dir` as `<sample_id>.wav` (160,640 samples, 16 kHz).

## Synthetic training pool

Training rows, synthetic evaluation items, silence clips and mixture stimuli are built from a pool
of 10-s, 16 kHz single-source clips and their mixtures (20,000 clips, 10,000 base clips; train
17,490 / validation 2,510). Part of this pool was built from an internal sound-effects library that
cannot be released, so the pool itself is not distributed. The remaining sources are public:

| Source | Used for | Link | License |
|---|---|---|---|
| FSD50K (evaluation set) | sound events | [Zenodo 4060432](https://zenodo.org/records/4060432) | per-clip Creative Commons licenses |
| VCTK 0.92 | speech | [Edinburgh DataShare](https://datashare.ed.ac.uk/handle/10283/3443) | CC BY 4.0 |
| VIVAE | non-speech vocalizations | [Zenodo 4066235](https://zenodo.org/records/4066235) | see record |
| Medley-solos-DB | solo instruments | [Zenodo 3464194](https://zenodo.org/records/3464194) | CC BY 4.0 |
| URMP | solo instrument tracks | [Dryad](https://doi.org/10.5061/dryad.ng3r749) | see record |
| GuitarSet | guitar | [Zenodo 3371780](https://zenodo.org/records/3371780) | CC BY 4.0 |
| AudioSet ontology and strong labels | names `t` and swapped names | [research.google.com/audioset](https://research.google.com/audioset/) | CC BY 4.0 (labels), CC BY-SA 4.0 (ontology) |

`bash data/download_public.sh data/raw` downloads and checks the public corpora (URMP needs a Dryad
login). To use the code with your own pool, provide a JSON or JSONL manifest with one row per clip:

| Field | Description |
|---|---|
| `example_id` | clip ID |
| `base_id` | ID of the base clip; every base has exactly two rows, one `clean` and one `contam` |
| `split` | `train` or `val` |
| `kind` | `single` (base clip alone, asked with its own name), `text_swap` (same audio, asked with another class name), `same_type` / `other_type` (base plus a donor of the same / a different class), `other_speaker` (base voice plus a different speaker; present in the paper pool, not selected by the builders) |
| `label` | `clean` (answer No) or `contam` (answer Yes) |
| `target_text` | name `t` used in the question |
| `base_category` | `sfx`, `animal`, `voice` or `music` |
| `audio16k` | path to the 10-s, 16 kHz mono WAV file |

`python -m exq.build_train_rows` then writes the CF-only and proposed training sets for seeds 0-2
(4,800 rows each; proposed = 3,840 name rows, 480 silence rows, 480 mixture rows) and the silence
evaluation set (100 clips x 2 names). `python -m exq.build_mix_stimuli` writes the synthetic
mixture stimuli of Table 3, and `python -m exq.build_eval_items --pool ... --alarm-names FILE`
writes the alarm/scream check of Fig. 3(a) (a text file with the 12 alarm/scream class names of
your pool).

The synthetic validation items and mixture stimuli match the paper only with the original pool
order and CLAP batch composition (the original run embedded additional names in the same CLAP
batches, which can change near-tie choices of `t'`). The real-track items are exact.

## MMAU test-mini

`python -m exq.mmau prepare --data <DIR>` downloads the 1,000-item test-mini split from
[Hugging Face](https://huggingface.co/datasets/gamma-lab-umd/MMAU-test-mini) (revision
`ccd9696c`, CC BY-NC 4.0) and the official `evaluation.py` from
[the MMAU repository](https://github.com/Sakshi113/MMAU) (commit `110127f5`, Apache-2.0).
