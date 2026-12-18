"""LoRA fine-tuning of Gemma 3n E4B on the proposed rows (single GPU, transformers 4.57.6).

Differences from the Qwen trainer follow the Gemma runs: LoRA dropout 0 with the model kept in
eval mode, z = logsumexp(Yes candidates) - logsumexp(No candidates), and per-row loss / 32 with
32 sequential backward passes per step.
"""
import argparse
import json
import math
from pathlib import Path
import random

import numpy as np
import torch
import yaml

from .common import LENGTH, PROMPTS, read
from .models import batch_external, candidates, external_logits, load_external

GEMMA_TARGETS = r'model\.language_model\.layers\.\d+\.(self_attn\.(q|k|v|o)_proj|mlp\.(gate|up|down)_proj)'


def main():
    from peft import LoraConfig, get_peft_model
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--rows', type=Path, required=True, help='proposed_s<seed>.json')
    parser.add_argument('--seed', type=int, required=True)
    parser.add_argument('--out', type=Path, required=True, help='adapter output directory')
    args = parser.parse_args()
    cfg = yaml.safe_load(args.config.read_text())
    opt, lora = cfg['train'], cfg['lora']
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    data = read(args.rows)
    examples, order = data['examples'], data['order']
    steps, size = opt['steps'], opt['batch']
    assert len(order) == steps * size
    torch.cuda.manual_seed_all(args.seed)
    processor, base = load_external('gemma', cfg['model'], cfg.get('revision'))
    yes, no = candidates(processor.tokenizer)
    model = get_peft_model(base, LoraConfig(r=lora['r'], lora_alpha=lora['alpha'], lora_dropout=lora['dropout'],
                                            bias='none', target_modules=GEMMA_TARGETS))
    modules = [n for n, m in model.named_modules() if hasattr(m, 'lora_A')]
    named = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    assert len(modules) == model.config.text_config.num_hidden_layers * 7
    assert named and all('.language_model.layers.' in n and '.lora_' in n for n, _ in named)
    parameters = [p for _, p in named]
    model.eval()
    assert not model.is_gradient_checkpointing
    optimizer = torch.optim.AdamW(parameters, lr=opt['lr'], weight_decay=opt['weight_decay'])
    warmup = opt['warmup_fraction']
    with torch.enable_grad():
        for step in range(1, steps + 1):
            progress = (step - 1) / steps
            lr = opt['lr'] * (progress / warmup if progress < warmup else
                              .5 * (1 + math.cos(math.pi * (progress - warmup) / (1 - warmup))))
            for group in optimizer.param_groups:
                group['lr'] = lr
            optimizer.zero_grad(set_to_none=True)
            loss_sum = 0.
            for index in order[(step - 1) * size:step * size]:
                r = examples[index]
                batch = batch_external('gemma', processor, r['audio16k'], PROMPTS['Q-ex'].format(t=r['target_text']),
                                       LENGTH['synthetic'], torch.bfloat16)
                values = external_logits('gemma', model, batch).float()
                z = torch.logsumexp(values[yes], 0) - torch.logsumexp(values[no], 0)
                loss = torch.nn.functional.binary_cross_entropy_with_logits(
                    z, torch.tensor(float(r['label'] == 'contam'), device='cuda')) / size
                assert torch.isfinite(loss), 'nonfinite loss'
                loss.backward()
                loss_sum += loss.item()
                del values, z, loss
            norm = torch.nn.utils.clip_grad_norm_(parameters, opt['grad_clip'], error_if_nonfinite=True)
            optimizer.step()
            print(json.dumps(dict(seed=args.seed, step=step, loss=loss_sum, lr=lr, grad_norm=float(norm))), flush=True)
    model.save_pretrained(args.out, safe_serialization=True, save_embedding_layers=False)


if __name__ == '__main__':
    main()
