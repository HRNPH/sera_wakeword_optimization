#!/usr/bin/env python3
"""Turn recorded WAVs into feature files the trainer can read.

    python scripts/make_features.py --dir data/recordings --out data

Expects data/recordings/positive/*.wav and data/recordings/negative/*.wav.
Writes data/real_pos.npy and data/real_neg.npy, shape (n, 28, 96).

Each clip becomes 4 shifted copies: left, as-is, right, further right. That way
the head sees the wake word landing at different points in its 1.28 s window.
"""

import argparse
import glob
import os
import sys
import wave

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

RATE = 16000
SHIFTS = (-RATE // 3, 0, RATE // 3, RATE // 2)


def load(path: str) -> np.ndarray:
    with wave.open(path) as w:
        d = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16)
        if w.getnchannels() == 2:
            d = d.reshape(-1, 2).mean(axis=1).astype(np.int16)
        return d


def make(files: list[str], out: str) -> None:
    from openwakeword.utils import compute_features_from_generator

    clips = [load(f) for f in files]
    length = RATE * 3

    def gen():
        for c in clips:
            for shift in SHIFTS:
                x = c
                if shift > 0:
                    x = np.concatenate([np.zeros(shift, np.int16), x])
                if len(x) < length:
                    x = np.concatenate([x, np.zeros(length - len(x), np.int16)])
                yield x[:length].reshape(1, -1)

    compute_features_from_generator(gen(), n_total=len(files) * len(SHIFTS),
                                    clip_duration=length, output_file=out)
    print(out, len(files), 'clips')


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dir', default='data/recordings')
    p.add_argument('--out', default='data')
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)
    outputs = {'positive': 'real_pos.npy', 'negative': 'real_neg.npy'}
    for kind, name in outputs.items():
        files = sorted(glob.glob(os.path.join(a.dir, kind, '*.wav')))
        if not files:
            raise SystemExit(f'no wavs in {a.dir}/{kind}')
        make(files, os.path.join(a.out, name))


if __name__ == '__main__':
    main()
