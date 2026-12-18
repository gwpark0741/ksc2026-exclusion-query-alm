"""Aggregate item scores into the paper's metrics (CPU only).

Pass the item files and one score file per seed (or a single file for zero-shot). Reported:
  pair accuracy (PA)   both answers of a counterfactual pair correct (t -> No, t' -> Yes for Q-ex),
                       tracks with a silent target excluded; per question type and group
  swap order / best-threshold PA (Sec. 3.2), Q-ex on real clean tracks
  alarm miss rate      Q-ex No rate on alarm/scream clips asked with familiar names (Fig. 3a)
  silence accuracy     Q-ex No rate on silent clips (Table 3)
  mixture Yes rate     Q-ex Yes rate per mixture condition (Table 3, condition 'different')
  real tracks          Q-ex Yes rate per category and target-absent / mixed AUROC vs clean tracks
                       on seed-averaged probabilities (Table 3, Fig. 3b)
A response is Yes when p > 0.5 (z > 0 for the real-track rates). CIs: clip bootstrap, 2,000 draws.
"""
import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np

from .common import BOOTSTRAP_SEED, estimate, rows, save

PAIR_PROMPTS = ['Q-ex', 'Q-neutral', 'Q-cancel', 'Q-direct']


def load_scores(path):
    """item_id -> (p, z); fp32 values (Qwen fp32_*, Gemma/Phi precision == 'fp32')."""
    out = {}
    for r in rows(path):
        if 'fp32_p' in r:
            out[r['item_id']] = (r['fp32_p'], r['fp32_z'])
        elif r.get('precision') == 'fp32':
            out[r['item_id']] = (r['p'], r['z'])
    return out


def pair_metrics(items, s):
    def yes(r):
        return s[r['item_id']][0] > .5
    result = {}
    for group in ('test_clean', 'val_single'):
        selected = [r for r in items if r.get('part') == 'P1' and r['group'] == group and not r['silent']]
        if not selected:
            continue
        result[group] = {}
        for prompt in PAIR_PROMPTS:
            rr = [r for r in selected if r['prompt'] == prompt]
            originals = {r['sample_id']: r for r in rr if r['variant'] == 0}
            swaps = [r for r in rr if r['variant'] != 0]
            if not swaps:
                continue
            result[group][prompt] = dict(
                pair_accuracy=estimate([([r['clip']], float(yes(r) == bool(r['label']) and yes(originals[r['sample_id']])
                                         == bool(originals[r['sample_id']]['label']))) for r in swaps]),
                swapped_name_no_rate=estimate([([r['clip']], float(not yes(r))) for r in swaps]),
                original_name_no_rate=estimate([([r['clip']], float(not yes(r))) for r in originals.values()]))
        qex = [r for r in selected if r['prompt'] == 'Q-ex' and r['variant'] > 0]
        if qex:
            originals = {r['sample_id']: r for r in selected if r['prompt'] == 'Q-ex' and r['variant'] == 0}
            pairs = [(s[originals[r['sample_id']]['item_id']][1], s[r['item_id']][1]) for r in qex]
            thresholds = {v for p in pairs for v in p}
            result[group]['Q-ex']['swap_higher_z'] = sum(b > a for a, b in pairs) / len(pairs)
            result[group]['Q-ex']['best_threshold_pair_accuracy'] = max(
                sum(a <= t < b for a, b in pairs) / len(pairs) for t in thresholds)
    return result


def rate_metrics(items, s):
    def yes(r):
        return s[r['item_id']][0] > .5
    result = {}
    alarm = [r for r in items if r.get('part') == 'P3' and r['prompt'] == 'Q-ex' and r['variant'] != 0]
    if alarm:
        result['alarm_miss_rate'] = estimate([([r['clip']], float(not yes(r))) for r in alarm])
    silence = [r for r in items if r.get('part') == 'SILENCE']
    if silence:
        result['silence_no_rate'] = estimate([([r['clip']], float(not yes(r))) for r in silence])
    mix = [r for r in items if r['item_id'].startswith('MIX:') and r['prompt'] == 'Q-ex']
    for condition in ('one', 'two', 'three', 'different'):
        rr = [r for r in mix if r['condition'] == condition]
        if rr:
            result[f'mix_{condition}_yes_rate'] = estimate([([r['clip']], float(yes(r))) for r in rr])
    return result


def auroc(pos, neg):
    pos, neg = np.asarray(pos), np.asarray(neg)
    return float(((pos[:, None] > neg[None]).sum() + .5 * (pos[:, None] == neg[None]).sum()) / (len(pos) * len(neg)))


def track_metrics(items, seeds):
    tracks = [r for r in items if r['item_id'].startswith('TRACK:')]
    if not tracks:
        return {}
    by_cat = defaultdict(list)
    for r in tracks:
        by_cat[r['category']].append(r)
    # Yes rate (z > 0) per seed, then mean over seeds.
    result = {f'{c}_yes_rate': float(100 * np.mean([np.mean([s[r['item_id']][1] > 0 for r in by_cat[c]]) for s in seeds]))
              for c in ('clean', 'target_absent', 'mixed')}
    p = {r['item_id']: float(np.mean([s[r['item_id']][0] for s in seeds])) for r in tracks}
    for name, positive in (('target_absent', 'target_absent'), ('mixed', 'mixed')):
        pos, neg = by_cat[positive], by_cat['clean']
        byc = defaultdict(lambda: ([], []))
        for r in pos:
            byc[r['clip']][0].append(r['item_id'])
        for r in neg:
            byc[r['clip']][1].append(r['item_id'])
        clips = sorted(byc)
        rng = np.random.default_rng(BOOTSTRAP_SEED)
        draws = []
        for _ in range(2000):
            pick = rng.choice(clips, len(clips))
            pp = [i for c in pick for i in byc[c][0]]
            nn = [i for c in pick for i in byc[c][1]]
            if pp and nn:
                draws.append(auroc([p[i] for i in pp], [p[i] for i in nn]))
        result[f'{name}_vs_clean_auroc'] = dict(value=auroc([p[r['item_id']] for r in pos], [p[r['item_id']] for r in neg]),
                                                ci95=[float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5))],
                                                n=[len(pos), len(neg)])
    return result


def mean_over_seeds(per_seed):
    first = per_seed[0]
    if isinstance(first, dict):
        if 'value' in first:
            values = [v['value'] for v in per_seed]
            return dict(mean=float(np.mean(values)), seeds=values)
        return {k: mean_over_seeds([v[k] for v in per_seed]) for k in first}
    return dict(mean=float(np.mean(per_seed)), seeds=list(per_seed))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--items', type=Path, nargs='+', required=True,
                        help='item JSONL files; use data/eval/real_test_tracks.jsonl for track scores')
    parser.add_argument('--scores', type=Path, nargs='+', required=True, help='one score file per seed (item and track scores of one run concatenated)')
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    items = []
    for path in args.items:
        for r in rows(path):
            if 'item_id' not in r:  # a real_test_tracks.jsonl row
                r = dict(item_id=f"TRACK:{r['sample_id']}", clip=r['clip_id'], category=r['category'], prompt='Q-ex')
            items.append(r)
    seeds = [load_scores(p) for p in args.scores]
    scored = [r for r in items if r['item_id'] in seeds[0]]
    per_seed = [dict(pairs=pair_metrics(scored, s), rates=rate_metrics(scored, s)) for s in seeds]
    summary = dict(seed_mean=mean_over_seeds(per_seed), per_seed=per_seed, tracks=track_metrics(scored, seeds))
    save(args.out, summary)
    print(json.dumps(summary['seed_mean'], indent=1))


if __name__ == '__main__':
    main()
