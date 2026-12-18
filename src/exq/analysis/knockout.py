"""Attention knockout on Qwen2.5-Omni 7B (Sec. 3.4, 5.4).

In the selected text layers, attention from every later position to the condition-name tokens
(both occurrences of t in Q-ex) is blocked with -inf in the 4-D attention mask. `none` passes the
same explicit causal mask without blocking. With --control, the same number of other question
tokens (no special tokens, never the name) is blocked in the middle layers, drawn twice (d0, d1)
with a per-item seed.

Reported per condition: swap AUROC of p between t (variant 0) and t' on real clean tracks
(1 - p for the existence question), target-absent vs clean AUROC, and pair accuracy.
"""
import argparse
import hashlib
import json
from pathlib import Path
import random

import numpy as np
import soundfile as sf
import torch
import yaml
from sklearn.metrics import roc_auc_score

from ..common import BOOTSTRAP_SEED, PROMPTS, audio_path, rows, save
from ..models import dual_score, expected_length, load_qwen

QUESTIONS = {'O': PROMPTS['Q-ex'], 'T': PROMPTS['Q-direct']}
LAYERS = dict(none=[], low=list(range(10)), mid=list(range(10, 19)), high=list(range(19, 28)))


def jobs(pair_items, tracks, synthetic_items=()):
    """Real clean-track pairs (Q-ex items, all 4 names), optional synthetic pairs, then A/B tracks."""
    out = []
    for r in [*rows(pair_items), *[x for p in synthetic_items for x in rows(p)]]:
        if r['part'] == 'P1' and r['prompt'] == 'Q-ex':
            out.append(dict(group=r['group'], sample_id=r['sample_id'], variant=r['variant'], cluster=r['clip'],
                            target=r['target'], silent=r['silent'], audio=r.get('audio')))
    for r in rows(tracks):
        group = {'target_absent': 'A', 'clean': 'B'}.get(r['category'])
        if group:
            out.append(dict(group=group, sample_id=r['sample_id'], variant=0, cluster=r['clip_id'], target=r['target'],
                            silent=False, audio=None))
    return out


def item_id(job):
    return ':'.join(map(str, (job['group'], job['sample_id'], job['variant'])))


def template(processor, job, question):
    prompt = QUESTIONS[question].format(t=job['target'])
    messages = [dict(role='user', content=[dict(type='audio', audio=str(job['path'])), dict(type='text', text=prompt)])]
    return processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True), prompt


def spans(processor, text, target, prompt, question):
    """Token positions of every occurrence of the condition name inside the question."""
    encoded = processor.tokenizer(text, return_offsets_mapping=True)
    chunks = QUESTIONS[question].split('{t}')
    start = text.index(prompt) + len(chunks[0])
    positions = []
    for chunk in chunks[1:]:
        end = start + len(target)
        pos = [i for i, (a, b) in enumerate(encoded['offset_mapping']) if a < end and b > start]
        decoded = processor.tokenizer.decode([encoded['input_ids'][i] for i in pos])
        assert pos and decoded.lstrip(' ') == target, 'target-token reconstruction failed'
        positions.extend(pos)
        start = end + len(chunk)
    return encoded, sorted(set(positions))


def inputs(processor, job, question):
    text, prompt = template(processor, job, question)
    audio, sr = sf.read(job['path'], dtype='float32')
    assert sr == 16000 and audio.shape == (job['length'],) and np.isfinite(audio).all()
    batch = processor(text=[text], audio=[audio], sampling_rate=16000, padding=True, return_tensors='pt')
    audio_id = processor.tokenizer.convert_tokens_to_ids(processor.audio_token)
    count = int((batch.input_ids[0] == audio_id).sum())
    assert text.count(processor.audio_token) == 1 and count > 0
    expanded = text.replace(processor.audio_token, processor.audio_token * count)
    encoded, positions = spans(processor, expanded, job['target'], prompt, question)
    assert encoded['input_ids'] == batch.input_ids[0].tolist() and batch.attention_mask[0, -1]
    record = dict(positions=positions, audio_tokens=count, encoded=encoded, expanded=expanded, prompt=prompt)
    return batch.to('cuda', dtype=torch.bfloat16), record


class Knockout:
    """Forward pre-hooks on the 28 text attention modules that edit the 4-D attention mask."""

    def __init__(self, model):
        self.layers, self.positions, self.handles = set(), [], []
        modules = [m for m in model.modules() if m.__class__.__name__ == 'Qwen2_5OmniAttention']
        audio = [m for m in model.modules() if m.__class__.__name__ == 'Qwen2_5OmniAudioAttention']
        assert len(modules) == 28 and [m.layer_idx for m in modules] == list(range(28))
        assert all(m.config is model.model.config for m in modules)
        model.model.config._attn_implementation = 'sdpa'
        assert all(m.config._attn_implementation == 'sdpa' for m in audio)
        assert not model.model.has_sliding_layers
        for m in modules:
            self.handles.append(m.register_forward_pre_hook(self.mask, with_kwargs=True))

    def mask(self, module, args, kwargs):
        # `none` (no layers) still passes an explicit causal mask with a zero intervention.
        if self.layers and module.layer_idx not in self.layers:
            return args, kwargs
        h = kwargs.get('hidden_states', args[0] if args else None)
        n = h.shape[1]
        assert h.shape[0] == 1 and kwargs.get('past_key_values') is None
        base = kwargs['attention_mask']
        if base is None:
            base = torch.zeros((1, 1, n, n), dtype=h.dtype, device=h.device)
            base.masked_fill_(torch.ones((n, n), dtype=torch.bool, device=h.device).triu(1), -torch.inf)
        else:
            assert base.ndim == 4 and base.shape[-2:] == (n, n)
            if base.dtype == torch.bool:
                base = torch.zeros_like(base, dtype=h.dtype).masked_fill_(~base, -torch.inf)
        added = torch.zeros_like(base)
        if module.layer_idx in self.layers:
            for pos in self.positions:
                assert 0 <= pos < n
                added[:, :, pos + 1:, pos] = -torch.inf
        kwargs['attention_mask'] = base + added
        return args, kwargs

    def close(self):
        for h in self.handles:
            h.remove()


def control_positions(processor, job, record, k):
    encoded, expanded, prompt = record['encoded'], record['expanded'], record['prompt']
    start = expanded.index(prompt)
    end = start + len(prompt)
    targets = set(record['positions'])
    special = set(processor.tokenizer.all_special_ids)
    candidates = [i for i, (a, b) in enumerate(encoded['offset_mapping'])
                  if a < end and b > start and i not in targets and encoded['input_ids'][i] not in special]
    assert len(candidates) >= len(targets), 'too few unrelated candidate tokens'
    seed = int(hashlib.sha256(f'{item_id(job)}|d{k}'.encode()).hexdigest()[:8], 16)
    return sorted(random.Random(seed).sample(candidates, len(targets)))


def cluster_ci(y, p, clusters):
    unique = sorted(set(clusters))
    members = [np.flatnonzero(clusters == c) for c in unique]
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    values = []
    for _ in range(2000):
        idx = np.concatenate([members[i] for i in rng.integers(len(unique), size=len(unique))])
        if len(np.unique(y[idx])) == 2:
            values.append(float(roc_auc_score(y[idx], p[idx])))
    return np.quantile(values, [.025, .975]).tolist()


def metrics(selected, p):
    """Swap AUROC (real clean tracks incl. silent targets), A vs B AUROC, pair accuracy (220 tracks)."""
    result = {}
    for group in ('test_clean', 'val_single', 'A_vs_B'):
        idx = np.array([i for i, j in enumerate(selected) if (j['group'] in ('A', 'B') if group == 'A_vs_B' else j['group'] == group)])
        if not len(idx):
            continue
        y = np.array([int(selected[i]['group'] == 'A') if group == 'A_vs_B' else int(selected[i]['variant'] > 0) for i in idx])
        result[group] = dict(auroc=float(roc_auc_score(y, p[idx])), questions=len(idx))
        if group != 'val_single':
            result[group]['ci95'] = cluster_ci(y, p[idx], np.array([selected[i]['cluster'] for i in idx]))
    lookup = {(j['sample_id'], j['variant']): v for j, v in zip(selected, p) if j['group'] == 'test_clean'}
    ids = [j['sample_id'] for j in selected if j['group'] == 'test_clean' and j['variant'] == 0 and not j['silent']]
    result['pair_accuracy'] = float(np.mean([lookup[(s, 0)] <= .5 and lookup[(s, v)] > .5 for s in ids for v in (1, 2, 3)]))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--config', type=Path, required=True, help='configs/qwen2.5-omni-7b.yaml')
    parser.add_argument('--adapter', type=Path)
    parser.add_argument('--pair-items', type=Path, default=Path('data/eval/real_pair_items.jsonl'))
    parser.add_argument('--tracks', type=Path, default=Path('data/eval/real_test_tracks.jsonl'))
    parser.add_argument('--synthetic-items', type=Path, nargs='*', default=[])
    parser.add_argument('--audio-dir', type=Path, required=True)
    parser.add_argument('--question', choices=['O', 'T'], default='O', help='O = exclusion, T = existence')
    parser.add_argument('--layers', nargs='+', default=['none', 'low', 'mid', 'high'], choices=list(LAYERS))
    parser.add_argument('--control', action='store_true', help='also block random non-name question tokens (mid layers)')
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    cfg = yaml.safe_load(args.config.read_text())
    selected = jobs(args.pair_items, args.tracks, args.synthetic_items)
    if args.control:  # the control was run on real tracks only
        selected = [j for j in selected if j['group'] != 'val_single']
    for j in selected:
        j['path'] = audio_path(j, args.audio_dir)
        j['length'] = expected_length(j)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    processor, model, tokens = load_qwen(cfg['model'], cfg['family'], cfg.get('revision'))
    if args.adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, args.adapter).requires_grad_(False).eval()
    knockout = Knockout(model.get_base_model() if args.adapter else model)
    conditions = [(name, LAYERS[name], None) for name in args.layers]
    if args.control:
        conditions += [(f'ctrl-d{k}', LAYERS['mid'], k) for k in (0, 1)]
    summary = {}
    args.out.mkdir(parents=True, exist_ok=True)
    for name, layers, k in conditions:
        values = []
        with torch.inference_mode():
            for job in selected:
                batch, record = inputs(processor, job, args.question)
                knockout.layers = set(layers)
                knockout.positions = record['positions'] if k is None else control_positions(processor, job, record, k)
                value = dual_score(model, batch, tokens)
                values.append(dict(item_id=item_id(job), z=value['fp32_z'], p=value['fp32_p']))
        save(args.out / f'{args.question}_{name}.json', values)
        p = np.array([v['p'] for v in values])
        summary[name] = metrics(selected, 1 - p if args.question == 'T' else p)
        print(json.dumps({name: summary[name]}), flush=True)
    knockout.close()
    save(args.out / f'{args.question}_summary.json', summary)


if __name__ == '__main__':
    main()
