"""LoRA fine-tuning of Qwen2.5-Omni-3B/7B and Qwen3-Omni-30B-A3B on exclusion-question rows.

Loss: BCE on sigmoid(z), z = logit(Yes) - logit(No) at the first answer position;
label 1 (Yes) for rows with label 'contam', 0 (No) for 'clean'.
Launch with torchrun; the number of processes must equal `world_size` in the config
(4 for 3B/7B, 1 for 30B), with micro-batch 1 and gradient accumulation to batch 32.
"""
import argparse
from contextlib import nullcontext
from datetime import timedelta
import json
import math
import os
from pathlib import Path
import random

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
import yaml
from torch.nn.parallel import DistributedDataParallel as DDP

from .common import LENGTH, PROMPTS, read
from .models import encode, load_qwen

ALL_LINEAR = r'model\.layers\.\d+\.(self_attn\.(q|k|v|o)_proj|mlp\.(gate|up|down)_proj)'


def lora_model(cfg, seed):
    from peft import LoraConfig, get_peft_model
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    processor, model, tokens = load_qwen(cfg['model'], cfg['family'], cfg.get('revision'))
    layers = model.config.text_config.num_hidden_layers
    lora = cfg['lora']
    if lora['targets'] == 'all-linear':
        targets, per_layer = ALL_LINEAR, 7
    else:  # attention only; exact names keep the MoE experts and routers frozen
        targets, per_layer = [f'model.layers.{i}.self_attn.{p}_proj' for i in range(layers) for p in 'qkvo'], 4
    model = get_peft_model(model, LoraConfig(r=lora['r'], lora_alpha=lora['alpha'], lora_dropout=lora['dropout'],
                                             bias='none', target_modules=targets))
    modules = [n for n, m in model.named_modules() if hasattr(m, 'lora_A')]
    assert len(modules) == layers * per_layer
    parameters = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    assert parameters and all('.model.layers.' in n and '.lora_' in n for n, p in parameters)
    if per_layer == 4:
        assert all('.self_attn.' in n and not any(s in n.lower() for s in ('router', 'expert', 'audio', 'gate', 'mlp'))
                   for n, p in parameters)
    assert all(torch.count_nonzero(p) == 0 for n, p in parameters if 'lora_B' in n)
    model.config.use_cache = False
    return processor, model, tokens, [p for n, p in parameters]


def logits(processor, model, tokens, row):
    batch = encode(processor, row['audio16k'], PROMPTS['Q-ex'].format(t=row['target_text']), LENGTH['synthetic'])
    values = model(**batch, use_cache=False).logits[:, -1, tokens].float()
    return values[:, 0] - values[:, 1]


def train_batch(processor, model, tokens, rows, parameters, optimizer, micro, clip):
    """One optimizer step over `rows`, split across ranks; every row has loss weight 1."""
    model.train()
    optimizer.zero_grad(set_to_none=True)
    rank, world = dist.get_rank(), dist.get_world_size()
    denominator = float(len(rows))
    local = rows[rank::world]
    rounds = math.ceil(math.ceil(len(rows) / world) / micro)
    loss_sum = torch.zeros((), device='cuda')
    for batch in range(rounds):
        rr = local[batch * micro:(batch + 1) * micro]
        # Keep all ranks in the final collective without duplicating a training sample.
        weights = [1.] * len(rr) if rr else [0.]
        rr = rr or [rows[0]]
        context = model.no_sync() if batch < rounds - 1 else nullcontext()
        with context:
            z = torch.cat([logits(processor, model, tokens, r) for r in rr])
            y = torch.tensor([float(r['label'] == 'contam') for r in rr], device='cuda')
            loss = (F.binary_cross_entropy_with_logits(z, y, reduction='none') *
                    torch.tensor(weights, device='cuda')).sum() / denominator
            assert torch.isfinite(loss), 'nonfinite training loss'
            (loss * world).backward()
            loss_sum += loss.detach()
    dist.all_reduce(loss_sum)
    norm = torch.nn.utils.clip_grad_norm_(parameters, clip, error_if_nonfinite=True)
    optimizer.step()
    return float(loss_sum), float(norm)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--rows', type=Path, required=True, help='cf_s<seed>.json or proposed_s<seed>.json')
    parser.add_argument('--seed', type=int, required=True)
    parser.add_argument('--out', type=Path, required=True, help='adapter output directory')
    args = parser.parse_args()
    cfg = yaml.safe_load(args.config.read_text())
    opt = cfg['train']
    torch.cuda.set_device(int(os.environ['LOCAL_RANK']))
    dist.init_process_group('nccl', timeout=timedelta(minutes=20))
    assert dist.get_world_size() == opt['world_size'], 'launch torchrun with nproc_per_node = world_size'
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    data = read(args.rows)
    examples, order = data['examples'], data['order']
    steps, size = opt['steps'], opt['batch']
    assert len(order) == steps * size
    processor, model, tokens, parameters = lora_model(cfg, args.seed)
    model = DDP(model, device_ids=[torch.cuda.current_device()], broadcast_buffers=False)
    optimizer = torch.optim.AdamW(parameters, lr=opt['lr'], weight_decay=opt['weight_decay'])
    warmup = opt['warmup_fraction']
    for step in range(1, steps + 1):
        progress = (step - 1) / steps
        lr = opt['lr'] * (progress / warmup if progress < warmup else
                          .5 * (1 + math.cos(math.pi * (progress - warmup) / (1 - warmup))))
        for group in optimizer.param_groups:
            group['lr'] = lr
        loss, norm = train_batch(processor, model, tokens, [examples[i] for i in order[(step - 1) * size:step * size]],
                                 parameters, optimizer, opt['micro_batch'], opt['grad_clip'])
        if dist.get_rank() == 0:
            print(json.dumps(dict(seed=args.seed, step=step, loss=loss, grad_norm=norm, lr=lr)), flush=True)
    if dist.get_rank() == 0:
        model.module.save_pretrained(args.out, safe_serialization=True)
    dist.barrier()
    dist.destroy_process_group()


if __name__ == '__main__':
    main()
