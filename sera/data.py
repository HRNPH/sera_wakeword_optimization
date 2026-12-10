"""Datasets: TTS positives, corpus negatives, your own takes."""

import os

import numpy as np
import torch

from .features import generated_features


def frame_windows(feat: np.ndarray, L: int = 16, stride: int = 4) -> np.ndarray:
    """(clips, frames, 96) -> (windows, 16, 96), the shape the head takes."""
    return np.stack([x[s:s+L] for x in feat for s in range(0, x.shape[0]-L+1, stride)])


def split_takes(path: str, n_takes: int, test_frac: float, seed: int = 0):
    """Split your recordings by take.

    One take is stored as several shifted copies of the same audio. Splitting by
    copy would leak the answer: the test set would contain the training audio.
    """
    w = frame_windows(np.load(path)).reshape(n_takes, -1, 16, 96)
    perm = np.random.default_rng(seed).permutation(n_takes)
    k = int(round(n_takes * (1 - test_frac)))
    return w[perm[:k]].reshape(-1, 16, 96), w[perm[k:]].reshape(-1, 16, 96)


def corpus_negatives(path: str, n: int, seed: int = 0) -> np.ndarray:
    """n random 16-frame windows from the big corpus. Sorted index = fast read."""
    mm = np.load(path, mmap_mode='r')
    idx = np.sort(np.random.default_rng(seed).choice(len(mm), n, replace=False))
    return mm[idx].astype(np.float16)


def training_sets(cfg, dev: str):
    """Tensors ready for training, plus the held-out positive takes."""
    real_pos = os.path.join(cfg.data_dir, 'real_pos.npy')
    real_neg = os.path.join(cfg.data_dir, 'real_neg.npy')

    rp_train, rp_test = split_takes(real_pos, cfg.n_recordings, cfg.test_frac, cfg.seed)
    rn_train, _ = split_takes(real_neg, cfg.n_recordings, cfg.test_frac, cfg.seed)
    pool = corpus_negatives(cfg.corpus, 5_000, cfg.seed)

    g = torch.Generator().manual_seed(cfg.seed)

    def sample(arr, n):
        a = torch.as_tensor(arr)
        return a[torch.randperm(len(a), generator=g)[:n]].float().to(dev)

    xp = torch.cat([sample(generated_features(cfg), cfg.n_pos_gen),
                    sample(rp_train, cfg.n_pos_real)])
    xn = torch.cat([sample(pool, cfg.n_neg_corpus),
                    sample(rn_train, cfg.n_neg_real)])
    y = torch.cat([torch.ones(len(xp), 1, device=dev), torch.zeros(len(xn), 1, device=dev)])
    return xp, xn, y, rp_test
