"""Shared constants and small I/O helpers."""
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

# Exclusion question (Q-ex) and its controls. Q-direct is the existence question.
PROMPTS = {
    'Q-ex': 'Listen to the entire audio. Other than {t}, is any different type of sound audible at any time? Multiple instances of {t} do not count as another sound. Answer exactly Yes or No.',
    'Q-neutral': 'Listen to the entire audio. Is there any sound in this audio that is not {t}? Answer exactly Yes or No.',
    'Q-cancel': 'Listen to the entire audio. {t} may or may not be present in this audio. Other than {t}, is any different type of sound audible at any time? Multiple instances of {t} do not count as another sound. Answer exactly Yes or No.',
    'Q-direct': 'Listen to the entire audio. Is {t} audible at any time? Answer exactly Yes or No.',
    'Q-count': 'Listen to the entire audio. Is more than one type of sound audible at any time? Answer exactly Yes or No.',
}
SR = 16000
# Expected waveform lengths: synthetic 10-s clips and real separated tracks.
LENGTH = {'synthetic': 160000, 'real': 160640}
BOOTSTRAP_SEED = 20261012


def read(path):
    return json.loads(Path(path).read_text())


def rows(path):
    with Path(path).open() as f:
        return [json.loads(line) for line in f if line.strip()]


def save(path, obj):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with Path(path).open('w') as f:
        json.dump(obj, f, indent=2, ensure_ascii=False, allow_nan=False)
        f.write('\n')


def write_rows(path, records):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with Path(path).open('w') as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False, allow_nan=False) + '\n')


def digest_rows(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                     separators=(',', ':')).encode()).hexdigest()


def audio_path(item, audio_dir):
    """Explicit `audio` field (absolute or relative to audio_dir), else <audio_dir>/<sample_id>.wav."""
    if item.get('audio'):
        path = Path(item['audio'])
        return path if path.is_absolute() or audio_dir is None else Path(audio_dir) / path
    return Path(audio_dir) / f"{item['sample_id']}.wav"


def estimate(observations):
    """Mean with a clip-level bootstrap CI (2,000 draws). observations: [(clips, value)].

    Each draw samples clips with replacement and keeps all their rows.
    """
    by_clip = defaultdict(lambda: [0., 0.])
    for clips, value in observations:
        for clip in clips:
            by_clip[clip][0] += value / len(clips)
            by_clip[clip][1] += 1 / len(clips)
    a = np.array([by_clip[k] for k in sorted(by_clip)])
    point = a[:, 0].sum() / a[:, 1].sum()
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    w = rng.multinomial(len(a), np.full(len(a), 1 / len(a)), size=2000)
    draws = (w @ a[:, 0]) / (w @ a[:, 1])
    return dict(value=float(point), ci95=np.quantile(draws, [.025, .975]).tolist(),
                n=len(observations), clips=len(a))
