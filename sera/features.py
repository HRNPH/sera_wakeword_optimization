"""Audio -> the 16x96 numbers the head eats.

The mel spectrogram and the speech embedding are openWakeWord's, frozen.
"""

import glob
import os

import numpy as np
import soundfile as sf


def clips_to_features(wavs: list[str], seconds: float) -> np.ndarray:
    """Pad/trim each clip to `seconds`, then embed. Returns (n, frames, 96)."""
    from openwakeword.utils import AudioFeatures
    from scipy.signal import resample_poly

    n = int(16000 * seconds)
    audio = np.zeros((len(wavs), n), np.int16)
    for i, f in enumerate(wavs):
        a, sr = sf.read(f, dtype='float32')
        if a.ndim > 1:
            a = a.mean(1)
        if sr != 16000:
            a = resample_poly(a, 16000, sr)
        audio[i, :min(len(a), n)] = (np.clip(a, -1, 1) * 32767).astype(np.int16)[:n]

    embedder = AudioFeatures()
    # ncpu=1 on purpose: ncpu>1 deadlocks in Colab's kernel
    return np.concatenate([embedder.embed_clips(audio[i:i+200], batch_size=32, ncpu=1)
                           for i in range(0, len(audio), 200)])


def generated_features(cfg) -> np.ndarray:
    """Features for the TTS clips, cached next to the other features."""
    dst = f'{cfg.feat_dir}/gen_pos.npy'
    if not os.path.exists(dst):
        wavs = sorted(glob.glob(f'{cfg.clip_dir}/*.wav'))[:cfg.n_gen_clips]
        np.save(dst, clips_to_features(wavs, cfg.clip_seconds))
    return np.load(dst)
