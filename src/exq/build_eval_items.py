"""Build counterfactual question items (Sec. 3.1, 3.3, 5.5).

For each clean track (or synthetic single-source clip) with target name t, the swapped names t'
are the 3 of 12 fixed names with the lowest CLAP text cosine to t (laion/larger_clap_general).
Every question type (Q-ex, Q-neutral, Q-cancel, Q-direct) is asked with t (variant 0) and each t'
(variants 1-3); Q-count is asked once. Q-ex answers: t -> No, t' -> Yes; Q-direct is the reverse.

Outputs (JSONL, same schema as data/eval/real_pair_items.jsonl):
  real_pair_items.jsonl       from --tracks (the released file was built this way)
  synthetic_pair_items.jsonl  from --pool: single-source clips of 400 sampled validation pairs
  alarm_items.jsonl           from --pool and --alarm-names: alarm/scream clips asked with two
                              familiar household names (anomaly-monitoring check, Fig. 3a)
"""
import argparse
from collections import Counter
from pathlib import Path

import numpy as np

from .build_train_rows import load_pool
from .common import PROMPTS, rows, write_rows

PROBES = ['Man speaking', 'Baby crying', 'Piano', 'Electric guitar', 'Violin', 'Dog barking',
          'Bird chirping', 'Car engine', 'Water flowing', 'Siren', 'Applause', 'Glass breaking']
FAMILIAR = ['refrigerator hum', 'washing machine', 'television', 'air conditioner',
            'electric fan', 'microwave oven', 'vacuum cleaner', 'running water']
SEED = 20261019
VAL_SEED = 20261016


def clap_probes(targets):
    """3 lowest-cosine probe names per target."""
    import torch
    from transformers import AutoTokenizer, ClapTextModelWithProjection
    name = 'laion/larger_clap_general'
    tokenizer = AutoTokenizer.from_pretrained(name)
    clap = ClapTextModelWithProjection.from_pretrained(name).eval().cuda()
    texts = list(dict.fromkeys(PROBES + targets))
    embeddings = []
    with torch.inference_mode():
        for start in range(0, len(texts), 64):
            tokens = tokenizer(texts[start:start + 64], padding=True, return_tensors='pt').to('cuda')
            embeddings.append(torch.nn.functional.normalize(clap(**tokens).text_embeds, dim=-1).cpu().numpy())
    lookup = dict(zip(texts, np.concatenate(embeddings)))
    result = {}
    for target in targets:
        candidates = [(float(lookup[target] @ lookup[p]), i, p) for i, p in enumerate(PROBES)
                      if target.casefold() != p.casefold()]
        result[target] = [p for s, i, p in sorted(candidates)[:3]]
    return result


def item(part, group, sid, clip, actual, target, variant, prompt, silent=False, audio=None):
    yes = variant != 0
    if prompt == 'Q-direct':
        yes = not yes
    if prompt == 'Q-count':
        yes = False
    record = dict(item_id=f'{part}:{group}:{sid}:{prompt}:{variant}', part=part, group=group, sample_id=sid,
                  clip=clip, actual=actual, target=target, variant=variant, prompt=prompt,
                  text=PROMPTS[prompt].format(t=target), label=int(yes), silent=silent)
    if audio:
        record['audio'] = audio
    return record


def pair_items(sources, probes):
    """sources: [(group, sample_id, clip, target, silent, audio)] in a fixed order."""
    out = []
    for prompt in PROMPTS:
        for group, sid, clip, target, silent, audio in sources:
            names = [target] if prompt == 'Q-count' else [target] + probes[target]
            for variant, name in enumerate(names):
                out.append(item('P1', group, sid, clip, target, name, variant, prompt, silent, audio))
    return out


def validation_singles(pool):
    pairs = {}
    for row in pool:
        if row['split'] == 'val':
            pairs.setdefault(row['base_id'], []).append(row)
    chosen = sorted(np.random.default_rng(VAL_SEED).choice(sorted(pairs), 400, replace=False).tolist())
    return [r for b in chosen for r in pairs[b] if r['kind'] == 'single']


def alarm_items(pool, names):
    val = sorted([r for r in pool if r['split'] == 'val' and r['kind'] == 'single'], key=lambda r: r['example_id'])
    alarms = [r for r in val if r['target_text'] in names]
    train = {r[k] for r in pool if r['split'] == 'train' for k in ('base_id', 'example_id')}
    assert not ({r['base_id'] for r in alarms} | {r['example_id'] for r in alarms}) & train
    rng = np.random.default_rng(SEED)
    out = []
    for row in alarms:
        sid, clip, target, audio = row['example_id'], row['base_id'], row['target_text'], row['audio16k']
        familiar = rng.choice(FAMILIAR, 2, replace=False).tolist()
        out.append(item('P3', 'val_single', sid, clip, target, target, 0, 'Q-ex', audio=audio))
        for variant, name in enumerate(familiar, 1):
            for prompt in ('Q-ex', 'Q-direct'):
                out.append(item('P3', 'val_single', sid, clip, target, name, variant, prompt, audio=audio))
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--tracks', type=Path, help='data/eval/real_test_tracks.jsonl')
    parser.add_argument('--pool', type=Path, help='synthetic pool manifest')
    parser.add_argument('--alarm-names', type=Path, help='text file, one alarm/scream target name per line')
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    sources = []
    if args.tracks:
        clean = [r for r in rows(args.tracks) if r['category'] in ('clean', 'silent')]
        sources += [('test_clean', r['sample_id'], r['clip_id'], r['target'], r['category'] == 'silent', None)
                    for r in clean]
    if args.pool:
        pool = load_pool(args.pool)
        sources += [('val_single', r['example_id'], r['base_id'], r['target_text'], False, r['audio16k'])
                    for r in validation_singles(pool)]
    probes = clap_probes(list(dict.fromkeys(s[3] for s in sources)))
    items = pair_items(sources, probes)
    for group, name in (('test_clean', 'real_pair_items.jsonl'), ('val_single', 'synthetic_pair_items.jsonl')):
        selected = [r for r in items if r['group'] == group]
        if selected:
            write_rows(args.out / name, selected)
            print(name, Counter(r['prompt'] for r in selected))
    if args.pool and args.alarm_names:
        names = [s.strip() for s in args.alarm_names.read_text().splitlines() if s.strip()]
        write_rows(args.out / 'alarm_items.jsonl', alarm_items(pool, names))


if __name__ == '__main__':
    main()
