"""Condition contribution in the attention output of Qwen2.5-Omni-7B (Sec. 3.4, 5.4; Fig. 2b/c).

For the last input position (where the answer is produced) and every text layer, the attention
weights are recomputed in fp32 from the captured Q/K/V (original RoPE, mask and scaling). Keys are
split into 4 groups: condition-name tokens, audio tokens, other text, and the position itself.
contribution_share = || o_proj(sum of value vectors weighted by attention in the group) ||, normalized
over the 4 groups (LoRA on o_proj included). Only direct paths into the last position are measured.
Items: Q-ex with the own target name on clean tracks (234), target-absent (113) and clean audible
(220) tracks. The paper reports the target-group share averaged over the middle layers 10-18.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import yaml
from transformers.models.qwen2_5_omni.modeling_qwen2_5_omni import apply_rotary_pos_emb, repeat_kv

from ..common import BOOTSTRAP_SEED, audio_path, save
from ..models import dual_score, expected_length, load_qwen
from .knockout import Knockout, inputs, jobs

GROUPS = ['target', 'audio', 'text_other', 'self']
BANDS = dict(low=list(range(10)), mid=list(range(10, 19)), high=list(range(19, 28)))
METRICS = ['attention_mean', 'attention_max', 'contribution_share']


class Measurement:
    def __init__(self, model):
        self.handles, self.rows, self.errors = [], [], []
        modules = [m for m in model.modules() if m.__class__.__name__ == 'Qwen2_5OmniAttention']
        assert len(modules) == 28 and [m.layer_idx for m in modules] == list(range(28))
        for m in modules:
            self.handles.append(m.register_forward_pre_hook(self.begin, with_kwargs=True))
            for name in ('q_proj', 'k_proj', 'v_proj'):
                self.handles.append(getattr(m, name).register_forward_hook(self.capture(name)))
            self.handles.append(m.register_forward_hook(self.measure, with_kwargs=True))

    def capture(self, name):
        def hook(module, args, output):
            self.projections[name] = output
        return hook

    def begin(self, module, args, kwargs):
        assert module.config._attn_implementation == 'sdpa' and not module.training
        assert kwargs.get('past_key_values') is None and module.sliding_window is None
        self.projections = {}

    def start(self, batch, positions, audio_tokens, audio_id):
        ids = batch.input_ids[0]
        target = torch.zeros_like(ids, dtype=torch.bool)
        target[positions] = True
        audio = ids == audio_id
        last = torch.zeros_like(target)
        last[-1] = True
        self.groups = torch.stack([target, audio, ~(target | audio | last), last])
        assert bool((self.groups.sum(0) == 1).all()) and int(audio.sum()) == audio_tokens
        self.rows, self.errors = [], []

    def measure(self, module, args, kwargs, output):
        q, k, v = [self.projections[n].view(1, -1, h, module.head_dim).transpose(1, 2)
                   for n, h in (('q_proj', module.num_heads), ('k_proj', module.num_key_value_heads),
                                ('v_proj', module.num_key_value_heads))]
        q, k = apply_rotary_pos_emb(q, k, *kwargs['position_embeddings'])
        q = q[:, :, -1:, :]
        mask = kwargs['attention_mask']
        assert mask is not None and mask.ndim == 4
        mask = mask[:, :, -1:, :]
        keys = repeat_kv(k, module.num_key_value_groups)
        values = repeat_kv(v, module.num_key_value_groups)[0].float()
        logits = (q.float() @ keys.float().transpose(-2, -1)) * module.scaling + mask.float()
        alpha = logits.softmax(-1)[0, :, 0, :]
        self.errors.append((alpha.sum(-1) - 1).abs().max())
        weights = alpha.unsqueeze(0) * self.groups[:, None, :]
        shares = weights.sum(-1)
        contexts = torch.einsum('ghk,hkd->ghd', weights, values).reshape(4, -1)
        projection = module.o_proj
        base = projection.get_base_layer() if hasattr(projection, 'get_base_layer') else projection
        assert base.bias is None
        projected = F.linear(contexts, base.weight.float())
        if hasattr(projection, 'lora_A'):
            assert not projection.merged and not projection.disable_adapters
            for adapter in projection.active_adapters:
                if adapter in projection.lora_A:
                    a, b = projection.lora_A[adapter], projection.lora_B[adapter]
                    projected += F.linear(F.linear(contexts, a.weight.float()), b.weight.float()) * projection.scaling[adapter]
        norms = projected.norm(dim=-1)
        self.rows.append(torch.stack([shares.mean(-1), shares.max(-1).values, norms / norms.sum()], dim=-1))
        self.projections.clear()

    def finish(self):
        data = torch.stack(self.rows)
        assert len(self.rows) == 28 and float(torch.stack(self.errors).max()) <= 1e-4, 'attention normalization'
        return data.cpu().tolist()

    def close(self):
        for handle in self.handles:
            handle.remove()


def bootstrap(values, clusters):
    unique, inverse = np.unique(clusters, return_inverse=True)
    sums = np.zeros((len(unique),) + values.shape[1:], dtype=np.float64)
    np.add.at(sums, inverse, values)
    counts = np.bincount(inverse)
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    estimates = []
    for _ in range(2000):
        draws = rng.integers(len(unique), size=len(unique))
        estimates.append(sums[draws].sum(0) / counts[draws].sum())
    return dict(mean=values.mean(0).tolist(), ci95=np.quantile(estimates, [.025, .975], axis=0).tolist(), n=len(values))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--config', type=Path, required=True, help='configs/qwen2.5-omni-7b.yaml')
    parser.add_argument('--adapter', type=Path)
    parser.add_argument('--pair-items', type=Path, default=Path('data/eval/real_pair_items.jsonl'))
    parser.add_argument('--tracks', type=Path, default=Path('data/eval/real_test_tracks.jsonl'))
    parser.add_argument('--audio-dir', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    cfg = yaml.safe_load(args.config.read_text())
    selected = [j for j in jobs(args.pair_items, args.tracks) if j['variant'] == 0]
    for j in selected:
        j['path'] = audio_path(j, args.audio_dir)
        j['length'] = expected_length(j)
    processor, model, tokens = load_qwen(cfg['model'], cfg['family'], cfg.get('revision'))
    if args.adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, args.adapter).requires_grad_(False).eval()
    # The explicit causal mask of the knockout `none` condition; registered before the measurement hooks.
    baseline = Knockout(model.get_base_model() if args.adapter else model)
    measurement = Measurement(model)
    audio_id = processor.tokenizer.convert_tokens_to_ids(processor.audio_token)
    data = []
    with torch.inference_mode():
        for job in selected:
            batch, record = inputs(processor, job, 'O')
            measurement.start(batch, record['positions'], record['audio_tokens'], audio_id)
            dual_score(model, batch, tokens)
            data.append(measurement.finish())
    measurement.close()
    baseline.close()
    data = np.array(data)  # items x layers x groups x metrics
    clusters = np.array([j['cluster'] for j in selected])
    share = METRICS.index('contribution_share')
    summary = dict(items=len(selected), groups=GROUPS, bands=BANDS,
                   band_contribution_share={b: bootstrap(data[:, layers, :, share].mean(1), clusters)
                                            for b, layers in BANDS.items()},
                   layer_contribution_share=data[:, :, :, share].mean(0).tolist())
    args.out.parent.mkdir(parents=True, exist_ok=True)
    save(args.out, summary)
    mid = summary['band_contribution_share']['mid']['mean'][GROUPS.index('target')]
    print(json.dumps(dict(target_contribution_share_mid=mid)))


if __name__ == '__main__':
    main()
