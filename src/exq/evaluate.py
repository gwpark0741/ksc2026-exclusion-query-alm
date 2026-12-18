"""Score question items with a base model or a LoRA adapter; writes one JSON line per item.

Items: data/eval/real_pair_items.jsonl (counterfactual question pairs on real tracks), or the
files written by build_eval_items / build_train_rows / build_mix_stimuli. With --tracks, every
real test track is scored once with the exclusion question and its own target name (used for the
target-absent AUROC and the real rows of Table 3).
Qwen rows hold bf16_z/fp32_z/bf16_p/fp32_p (fp32 is the reported score); Gemma/Phi rows hold
z/p per precision.
"""
import argparse
import json
from pathlib import Path

import torch
import yaml

from .common import PROMPTS, audio_path, rows
from .models import (batch_external, candidates, dual_score, encode, expected_length, external_logits,
                     load_external, load_qwen, score_external)


def track_items(path):
    return [dict(item_id=f"TRACK:{r['sample_id']}", sample_id=r['sample_id'], clip=r['clip_id'], group='test',
                 category=r['category'], prompt='Q-ex', text=PROMPTS['Q-ex'].format(t=r['target']))
            for r in rows(path)]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--config', type=Path, required=True)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--items', type=Path, nargs='+', help='item JSONL file(s)')
    source.add_argument('--tracks', type=Path, help='data/eval/real_test_tracks.jsonl')
    parser.add_argument('--audio-dir', type=Path, help='directory with <sample_id>.wav (real tracks)')
    parser.add_argument('--adapter', type=Path, help='LoRA adapter directory (omit for zero-shot)')
    parser.add_argument('--parts', nargs='*', help='keep only these item parts (e.g. P1 P3)')
    parser.add_argument('--prompts', nargs='*', help='keep only these question types (e.g. Q-ex Q-direct)')
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    cfg = yaml.safe_load(args.config.read_text())
    items = track_items(args.tracks) if args.tracks else [r for p in args.items for r in rows(p)]
    items = [r for r in items if (not args.parts or r.get('part') in args.parts)
             and (not args.prompts or r['prompt'] in args.prompts)]
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    external = cfg['family'] in ('gemma', 'phi')
    if external:
        processor, model = load_external(cfg['family'], cfg['model'], cfg.get('revision'))
        yes, no = candidates(processor.tokenizer)
    else:
        processor, model, tokens = load_qwen(cfg['model'], cfg['family'], cfg.get('revision'))
    if args.adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, args.adapter).requires_grad_(False).eval()
    with args.out.open('w') as f, torch.inference_mode():
        if external:
            # fp32 first so fp32 LoRA weights are not rounded to bf16 before the fp32 pass. The zero-shot
            # paper run scored bf16 first, then fp32; the bf16 round trip is lossless, so fp32 values match.
            for precision, dtype in (('fp32', torch.float32), ('bf16', torch.bfloat16)):
                model.to(dtype=dtype)
                for item in items:
                    batch = batch_external(cfg['family'], processor, audio_path(item, args.audio_dir), item['text'],
                                           expected_length(item), dtype)
                    values = score_external(external_logits(cfg['family'], model, batch), yes, no)
                    f.write(json.dumps(dict(item_id=item['item_id'], prompt=item['prompt'], precision=precision,
                                            **values), allow_nan=False) + '\n')
        else:
            for i, item in enumerate(items):
                batch = encode(processor, audio_path(item, args.audio_dir), item['text'], expected_length(item))
                values = dual_score(model, batch, tokens, check=i < 8)
                f.write(json.dumps(dict(item_id=item['item_id'], prompt=item['prompt'], **values),
                                   allow_nan=False) + '\n')
                if (i + 1) % 100 == 0:
                    f.flush()
                    print(json.dumps(dict(completed=i + 1, total=len(items))), flush=True)


if __name__ == '__main__':
    main()
