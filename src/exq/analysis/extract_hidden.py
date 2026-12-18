"""Hidden states at the answer position for linear probing (Sec. 3.4, 5.4).

Each real target-absent and clean audible track is asked the exclusion question with its own
target name; the residual-stream vector at the last input position is saved for a fixed set of
layers (ans_0 = embeddings, ans_L = output of decoder layer L, before the final norm), together
with the fp32 z and the bf16 output probability.
"""
import argparse
from pathlib import Path

import numpy as np
import torch
import yaml

from ..common import PROMPTS, audio_path, rows
from ..models import dual_score, encode, expected_length, load_qwen

LAYERS = {28: [0, 4, 8, 12, 16, 20, 24, 28], 36: [0, 6, 12, 18, 24, 30, 36], 48: [0, 8, 16, 24, 32, 40, 48]}


class Features:
    def __init__(self, model):
        base = model.get_base_model() if hasattr(model, 'get_base_model') else model
        decoder = base.model.layers
        self.layers = LAYERS[len(decoder)]
        self.values, self.handles = {}, []
        self.handles.append(decoder[0].register_forward_pre_hook(self.embedding, with_kwargs=True))
        for l in self.layers[1:]:
            self.handles.append(decoder[l - 1].register_forward_hook(
                lambda m, a, o, l=l: self.hidden(l, o[0] if isinstance(o, tuple) else o)))

    def embedding(self, module, args, kwargs):
        self.hidden(0, kwargs.get('hidden_states', args[0] if args else None))

    def hidden(self, l, x):
        assert x.ndim == 3 and x.shape[0] == 1
        self.values[f'ans_{l}'] = x[0, -1].float().cpu().numpy().astype('float16')


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--adapter', type=Path)
    parser.add_argument('--tracks', type=Path, default=Path('data/eval/real_test_tracks.jsonl'))
    parser.add_argument('--audio-dir', type=Path, required=True)
    parser.add_argument('--balanced', action='store_true', help='spread the model over all visible GPUs (30B on 24 GB GPUs)')
    parser.add_argument('--out', type=Path, required=True, help='output .npz')
    args = parser.parse_args()
    cfg = yaml.safe_load(args.config.read_text())
    tracks = [r for r in rows(args.tracks) if r['category'] in ('target_absent', 'clean')]
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    extra = dict(device_map='balanced', max_memory={i: '22GiB' for i in range(torch.cuda.device_count())}) if args.balanced else {}
    processor, model, tokens = load_qwen(cfg['model'], cfg['family'], cfg.get('revision'), **extra)
    if args.adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, args.adapter).requires_grad_(False).eval()
    extractor = Features(model)
    features, z, p = {}, [], []
    for r in tracks:
        extractor.values = {}
        item = dict(sample_id=r['sample_id'], group='test')
        batch = encode(processor, audio_path(item, args.audio_dir), PROMPTS['Q-ex'].format(t=r['target']),
                       expected_length(item), device='cuda:0')
        value = dual_score(model, batch, tokens)
        z.append(value['fp32_z'])
        p.append(value['bf16_p'])
        for key, vector in extractor.values.items():
            features.setdefault(key, []).append(vector)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out, sample_id=np.array([r['sample_id'] for r in tracks]),
                        clip_id=np.array([r['clip_id'] for r in tracks]),
                        label=np.array([int(r['category'] == 'target_absent') for r in tracks]),
                        fp32_z=np.array(z, dtype='float32'), bf16_p=np.array(p, dtype='float32'),
                        **{k: np.stack(v) for k, v in features.items()})


if __name__ == '__main__':
    main()
