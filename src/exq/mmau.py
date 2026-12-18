"""MMAU test-mini (1,000 items): greedy answer generation and the official string_match scorer.

  python -m exq.mmau prepare --data DIR       # download the official parquet and evaluation.py
  python -m exq.mmau run --data DIR --config C [--adapter A] --out preds.jsonl
Accuracy = mean of `correct`. Audio is downmixed to mono and resampled to 16 kHz; no trimming.
"""
import argparse
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import urllib.request

import numpy as np

HF_REV = 'ccd9696c0111ea7060827598f310558df0b71b0a'
GH_REV = '110127f54c0dfba3faa5ec9feee4a7e4148679c5'
PARQUET_SHA = '54b76f440db843546f9ad49a1518cc22371f63a266f034ba6bd4343b7b6fde86'
PARQUET_URL = f'https://huggingface.co/datasets/gamma-lab-umd/MMAU-test-mini/resolve/{HF_REV}/test_mini.parquet'
# Prompt from https://github.com/Sakshi113/MMAU/issues/3#issuecomment-2447795172
PROMPT = '{question}  Select one option from the provided choices.\n{choices}.'
EOS = [151645, 151643]


def sha256(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def matcher(data):
    spec = importlib.util.spec_from_file_location('mmau_official', data / 'evaluation.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.string_match


def prepare(data):
    import pyarrow.parquet as pq
    data.mkdir(parents=True, exist_ok=True)
    parquet = data / 'test_mini.parquet'
    if not parquet.exists():
        urllib.request.urlretrieve(PARQUET_URL, parquet)
    assert sha256(parquet) == PARQUET_SHA
    for name in ['LICENSE', 'evaluation.py']:
        url = f'https://raw.githubusercontent.com/Sakshi113/MMAU/{GH_REV}/{name}'
        (data / name).write_bytes(urllib.request.urlopen(url, timeout=60).read())
    (data / 'audio').mkdir(exist_ok=True)
    items = []
    for packed in pq.read_table(parquet).to_pylist():
        row = json.loads(packed['other_attributes'])
        assert all(c.startswith(f'({chr(65 + i)}) ') for i, c in enumerate(packed['choices']))
        row.update(question=packed['instruction'], choices=[c[4:] for c in packed['choices']], answer=packed['answer'][4:])
        path = data / 'audio' / f"{row['id']}.wav"
        path.write_bytes(packed['context']['bytes'])
        row['audio_path'] = path.name
        items.append(row)
    assert len(items) == 1000 and all(r['answer'] in r['choices'] for r in items)
    (data / 'items.json').write_text(json.dumps(items, indent=2, ensure_ascii=False) + '\n')
    match = matcher(data)
    assert match('Man', 'Man', ['Man', 'Woman', 'Child', 'Robot'])
    assert not match('Man', 'Man or Woman', ['Man', 'Woman', 'Child', 'Robot'])


def run(data, config, adapter, out):
    import soundfile as sf
    import torch
    import yaml
    from scipy.signal import resample_poly
    from .models import load_qwen
    cfg = yaml.safe_load(config.read_text())
    processor, model, _ = load_qwen(cfg['model'], cfg['family'], cfg.get('revision'))
    if adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, adapter).requires_grad_(False).eval()
    match = matcher(data)
    items = json.loads((data / 'items.json').read_text())
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open('w') as f, torch.inference_mode():
        for i, item in enumerate(items):
            path = data / 'audio' / Path(item['audio_path']).name
            x, sr = sf.read(path, dtype='float32', always_2d=True)
            assert np.isfinite(x).all() and len(x)
            x = x.mean(axis=1)
            if sr != 16000:
                g = math.gcd(sr, 16000)
                x = resample_poly(x, 16000 // g, sr // g)
            text = PROMPT.format(question=item['question'], choices=item['choices'])
            messages = [dict(role='user', content=[dict(type='audio', audio=str(path)), dict(type='text', text=text)])]
            template = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            batch = processor(text=[template], audio=[x], sampling_rate=16000, padding=True,
                              return_tensors='pt').to('cuda', dtype=torch.bfloat16)
            assert batch.attention_mask[:, -1].all()
            output = model.generate(**batch, do_sample=False, num_beams=1, max_new_tokens=64, repetition_penalty=1.,
                                    use_cache=True, eos_token_id=EOS)
            raw = output[0, batch.input_ids.shape[1]:].tolist()
            stop = next((j for j, t in enumerate(raw) if t in EOS), len(raw))
            prediction = processor.tokenizer.decode(raw[:stop], skip_special_tokens=True,
                                                    clean_up_tokenization_spaces=False).strip()
            f.write(json.dumps(dict(id=item['id'], task=item['task'], answer=item['answer'], model_output=prediction,
                                    correct=bool(match(item['answer'], prediction, item['choices']))),
                               ensure_ascii=False) + '\n')
            if (i + 1) % 50 == 0:
                f.flush()
                print(json.dumps(dict(completed=i + 1, total=len(items))), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('action', choices=['prepare', 'run'])
    parser.add_argument('--data', type=Path, required=True, help='MMAU test-mini directory')
    parser.add_argument('--config', type=Path)
    parser.add_argument('--adapter', type=Path)
    parser.add_argument('--out', type=Path)
    args = parser.parse_args()
    if args.action == 'prepare':
        prepare(args.data)
    else:
        run(args.data, args.config, args.adapter, args.out)
        scores = [json.loads(s)['correct'] for s in args.out.read_text().splitlines()]
        print(json.dumps(dict(n=len(scores), accuracy=float(np.mean(scores)))))


if __name__ == '__main__':
    main()
