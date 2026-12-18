"""Build the counterfactual training rows (Sec. 4) from a synthetic clip pool.

Per training seed (0, 1, 2), 4,800 rows = 150 steps x batch 32:
  1. counterfactual (CF) pairs: 2,400 single-source clips, each asked with its own name t
     (label clean -> answer No) and with a swapped name t' (label contam -> answer Yes);
  2. silence: 240 of these pairs get digital zero (120) or pink noise at -60 dBFS (120), answer No;
  3. mixture: 240 other pairs are replaced by same-type (No) / other-type (Yes) mixture pairs.
The CF-only set is step 1; the proposed set is steps 1-3. All models use the same rows.

Pool format (JSON list or JSONL, one row per example): example_id, base_id, split (train/val),
kind (single | text_swap | same_type | other_type | other_speaker), label (clean | contam),
target_text, audio16k (path to a 10-s 16 kHz clip), base_category.
"""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np
import soundfile as sf

from .common import PROMPTS, SR, LENGTH, digest_rows, save, write_rows

PAIRS = 2400
STEPS, BATCH = 150, 32
SILENCE_SEED, MIX_SEED, SILENCE_EVAL_SEED = 20261021, 20261022, 20261031


def load_pool(path):
    text = Path(path).read_text()
    return json.loads(text) if text.lstrip().startswith('[') else [json.loads(s) for s in text.splitlines() if s.strip()]


def train_pairs(pool):
    pairs = {}
    for row in pool:
        if row['split'] == 'train':
            pairs.setdefault(row['base_id'], []).append(row)
    assert all(len(rr) == 2 and {r['label'] for r in rr} == {'clean', 'contam'} for rr in pairs.values())
    return pairs


def cf_selection(pairs, seed):
    """2,400 single/text_swap pairs and a 4,800-row order (one permutation)."""
    one = sorted(b for b, rr in pairs.items() if {r['kind'] for r in rr} == {'single', 'text_swap'})
    rng = np.random.default_rng(seed)
    chosen = sorted(rng.permutation(one)[:PAIRS].tolist())
    examples = [r for b in chosen for r in sorted(pairs[b], key=lambda r: r['example_id'])]
    order = []
    while len(order) < STEPS * BATCH:
        order.extend(rng.permutation(len(examples)).tolist())
    order = order[:STEPS * BATCH]
    assert len(examples) == 2 * PAIRS and len({r['example_id'] for r in examples}) == len(examples)
    return examples, order, chosen


def waveform(kind, rng):
    n = LENGTH['synthetic']
    if kind == 'zero':
        return np.zeros(n, dtype=np.float32)
    spectrum = np.fft.rfft(rng.standard_normal(n))
    spectrum[0] = 0
    spectrum[1:] /= np.sqrt(np.fft.rfftfreq(n, 1 / SR)[1:])
    x = np.fft.irfft(spectrum, n=n)
    return (x * (.001 / np.sqrt(np.mean(x * x)))).astype(np.float32)  # -60 dBFS RMS


def write_audio(path, kind, rng):
    path.parent.mkdir(parents=True, exist_ok=True)
    x = waveform(kind, rng)
    sf.write(path, x, SR, subtype='FLOAT')
    actual, sr = sf.read(path, dtype='float32')
    assert sr == SR and np.array_equal(x, actual)
    return str(path)


def add_silence(examples, seed, audio_dir):
    bases = sorted({r['base_id'] for r in examples})
    chosen = np.random.default_rng(SILENCE_SEED).choice(bases, 240, replace=False).tolist()
    noise_rng = np.random.default_rng(np.random.SeedSequence([SILENCE_SEED, seed]))
    names, changed = set(), set()
    for index, base in enumerate(chosen):
        path = write_audio(audio_dir / f'train_s{seed}' / f'{index:03d}.wav', 'zero' if index < 120 else 'pink', noise_rng)
        for i, row in enumerate(examples):
            if row['base_id'] == base:
                assert row['kind'] in ('single', 'text_swap')
                names.add(row['target_text'])
                changed.add(row['example_id'])
                examples[i] = dict(row, audio16k=path, label='clean')
    assert len(changed) == 480
    return chosen, changed, names


def add_mix(examples, original, chosen, silence_pairs, pairs):
    candidates = sorted(b for b, rr in pairs.items() if {r['kind'] for r in rr} == {'same_type', 'other_type'})
    remaining = sorted(set(chosen) - set(silence_pairs))
    replaced = np.random.default_rng(MIX_SEED).choice(remaining, 240, replace=False).tolist()
    # The donor draw has its own fixed seed.
    donors = np.random.default_rng(MIX_SEED).choice(candidates, 240, replace=False).tolist()
    positions = {r['example_id']: i for i, r in enumerate(original)}
    for base, donor in zip(replaced, donors):
        old_pair = sorted([r for r in original if r['base_id'] == base], key=lambda r: r['example_id'])
        new_pair = sorted(pairs[donor], key=lambda r: r['example_id'])
        assert len(old_pair) == len(new_pair) == 2 and len({r['target_text'] for r in new_pair}) == 1
        assert {r['kind']: r['label'] for r in new_pair} == {'same_type': 'clean', 'other_type': 'contam'}
        for old, new in zip(old_pair, new_pair):
            examples[positions[old['example_id']]] = dict(new)
    assert not set(replaced) & set(silence_pairs)
    return replaced, donors


def silence_eval(pool, train_names, audio_dir):
    """100 silent clips (50 zero, 50 pink) x 2 names unseen in silence training rows."""
    val = [r for r in pool if r['split'] == 'val' and r['kind'] == 'single']
    names = [r['target_text'] for r in val if r['target_text'] not in train_names]
    rng = np.random.default_rng(SILENCE_EVAL_SEED)
    noise_rng = np.random.default_rng(SILENCE_EVAL_SEED)
    items = []
    for index in range(100):
        path = write_audio(audio_dir / 'eval' / f'{index:03d}.wav', 'zero' if index < 50 else 'pink', noise_rng)
        chosen = []
        while len(chosen) < 2:
            name = str(rng.choice(names))
            if name not in chosen:
                chosen.append(name)
        for variant, name in enumerate(chosen):
            items.append(dict(item_id=f'SILENCE:{index:03d}:{variant}', sample_id=f'silence_{index:03d}',
                              clip=f'silence_{index:03d}', part='SILENCE', group='val_single', audio=path,
                              target=name, actual=None, variant=variant, prompt='Q-ex',
                              text=PROMPTS['Q-ex'].format(t=name), label=0, silent=True))
    return items


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--pool', type=Path, required=True, help='synthetic pool manifest (JSON or JSONL)')
    parser.add_argument('--out', type=Path, required=True, help='output directory')
    args = parser.parse_args()
    pool = load_pool(args.pool)
    pairs = train_pairs(pool)
    audio_dir = args.out / 'silence_audio'
    train_names = set()  # silence-eval names exclude names used in any seed's silence rows
    for seed in (0, 1, 2):
        examples, order, chosen = cf_selection(pairs, seed)
        save(args.out / f'cf_s{seed}.json', dict(examples=examples, order=order))
        original = [dict(r) for r in examples]
        silence_pairs, silence_ids, names = add_silence(examples, seed, audio_dir)
        train_names |= names
        replaced, donors = add_mix(examples, original, chosen, silence_pairs, pairs)
        assert len({r['example_id'] for r in examples}) == STEPS * BATCH
        assert Counter(r['kind'] for r in examples) == dict(single=2160, text_swap=2160, same_type=240, other_type=240)
        counts = Counter('mix' if r['kind'] in ('same_type', 'other_type') else
                         'silence' if r['example_id'] in silence_ids else 'name' for r in examples)
        assert counts == dict(name=3840, silence=480, mix=480)
        assert sum(r['label'] == 'clean' for r in examples) == 2640
        save(args.out / f'proposed_s{seed}.json', dict(
            examples=examples, order=order, counts=dict(counts), silence_pairs=silence_pairs,
            replaced_name_pairs=replaced, mix_pairs=donors,
            row_list_sha256=digest_rows(examples), training_order_sha256=digest_rows(order)))
        print(json.dumps(dict(seed=seed, counts=dict(counts))), flush=True)
    write_rows(args.out / 'silence_eval.jsonl', silence_eval(pool, train_names, audio_dir))


if __name__ == '__main__':
    main()
