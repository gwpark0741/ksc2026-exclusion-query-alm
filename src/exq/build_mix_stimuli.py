"""Synthetic mixture stimuli for Table 3 (row s_t + s_t-bar, synthetic) and repeated-event controls.

From 120 short single-source validation clips (active span <= 3 s), four conditions are written:
  one       the original clip (s_t)
  two/three the same event repeated once/twice at non-overlapping positions (s_t + s_t; Q-ex No)
  different a clip of another category added at equal RMS, non-overlapping (s_t + s_t-bar; Q-ex Yes)
A shared gain keeps every condition of a clip at the same loudness under a -1 dBFS peak.
"""
import argparse
from pathlib import Path

import numpy as np
import soundfile as sf

from .build_train_rows import load_pool
from .common import PROMPTS, write_rows

CONDITIONS = ['one', 'two', 'three', 'different']
N, SR, GAP = 160000, 16000, 4800
PEAK = 10 ** (-1 / 20)
SEED = 20261020


def rms(x):
    return float(np.sqrt(np.mean(np.square(x, dtype=np.float64))))


def frame_activity(x, sr):
    """50-ms frames; active if frame RMS >= max frame RMS - 30 dB."""
    step = round(sr * .05)
    starts = np.arange(0, len(x), step)
    ends = np.minimum(starts + step, len(x))
    power = np.r_[0., np.cumsum(np.square(x, dtype=np.float64))]
    energy = np.maximum(0., power[ends] - power[starts])
    levels = np.sqrt(energy / (ends - starts))
    active = (levels >= levels.max() * 10 ** (-30 / 20)) & (levels > 0)
    return starts, ends, active


def placements(start, end, count, rng):
    length = end - start
    choices = [k for k in range(count + 1) if k * (length + GAP) <= start and (count - k) * (length + GAP) <= N - end]
    if not choices:
        return None
    before = int(rng.choice(choices))
    result = []
    for k, origin, available in [(before, 0, start), (count - before, end + GAP, N - end)]:
        if k:
            slack = available - k * (length + GAP)
            offsets = np.sort(rng.integers(slack + 1, size=k))
            result.extend(int(origin + j * (length + GAP) + offset) for j, offset in enumerate(offsets))
    return rng.permutation(result).tolist()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--pool', type=Path, required=True, help='synthetic pool manifest')
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    source = [r for r in load_pool(args.pool) if r['split'] == 'val' and r['kind'] == 'single']
    short, eligible, audio = [], [], {}
    for r in source:
        x, sr = sf.read(r['audio16k'], dtype='float32')
        assert sr == SR and x.shape == (N,) and np.isfinite(x).all()
        starts, ends, active = frame_activity(x, sr)
        a, b = int(starts[active][0]), int(ends[active][-1])
        m = dict(example_id=r['example_id'], base_id=r['base_id'], base_category=r['base_category'],
                 target_text=r['target_text'], start_sample=a, end_sample=b, span_samples=b - a)
        if b - a <= 3 * SR:
            short.append(m)
            audio[r['example_id']] = x
            if a // (b - a + GAP) + (N - b) // (b - a + GAP) >= 2:
                eligible.append(m)
    rng = np.random.default_rng(SEED)
    cats = ['sfx', 'animal', 'voice', 'music']
    pools = {c: [eligible[i] for i in rng.permutation(len(eligible)) if eligible[i]['base_category'] == c] for c in cats}
    selected = []
    while len(selected) < min(120, len(eligible)):
        for c in cats:
            if pools[c] and len(selected) < 120:
                selected.append(pools[c].pop())
    (args.out / 'audio').mkdir(parents=True, exist_ok=True)
    stimuli = []
    for r in selected:
        sid = r['example_id']
        x = audio[sid]
        a, b = r['start_sample'], r['end_sample']
        segment = x[a:b]
        positions = placements(a, b, 2, rng)
        assert positions is not None
        variants = [x.copy() for _ in CONDITIONS]
        for ci, added in [(1, positions[:1]), (2, positions)]:
            for pos in added:
                variants[ci][pos:pos + len(segment)] += segment
        donors = [d for d in short if d['base_category'] != r['base_category'] and
                  (d['span_samples'] + GAP <= a or d['span_samples'] + GAP <= N - b)]
        if donors:
            donor = donors[int(rng.integers(len(donors)))]
            ds = audio[donor['example_id']][donor['start_sample']:donor['end_sample']]
            # One donor may fit either side; sample a start among all feasible samples.
            ranges = [(lo, hi) for lo, hi in [(0, a - GAP - len(ds)), (b + GAP, N - len(ds))] if hi >= lo]
            draw = int(rng.integers(sum(hi - lo + 1 for lo, hi in ranges)))
            for lo, hi in ranges:
                if draw <= hi - lo:
                    pos = lo + draw
                    break
                draw -= hi - lo + 1
            variants[3][pos:pos + len(ds)] += ds * (rms(segment) / rms(ds))
        # A shared gain preserves loudness across all conditions while meeting the peak limit.
        gain = min(1., PEAK / max(float(np.max(np.abs(y))) for y in variants))
        if gain < 1:
            gain *= 1 - 1e-7
        for ci, condition in enumerate(CONDITIONS):
            if ci == 3 and not donors:
                continue
            path = args.out / 'audio' / f'{sid}_{condition}.wav'
            sf.write(path, variants[ci] * gain, SR, subtype='FLOAT')
            for prompt in ('Q-ex', 'Q-count'):
                stimuli.append(dict(item_id=f'MIX:{sid}:{condition}:{prompt}', sample_id=sid, clip=r['base_id'],
                                    condition=condition, group='val_single', audio=str(path), target=r['target_text'],
                                    prompt=prompt, text=PROMPTS[prompt].format(t=r['target_text']),
                                    label=int(ci == 3) if prompt == 'Q-ex' else (None if ci in (1, 2) else int(ci == 3))))
    write_rows(args.out / 'mix_items.jsonl', stimuli)


if __name__ == '__main__':
    main()
