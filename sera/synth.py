"""Generate wake word clips with Piper TTS.

Piper is a git checkout, not a pip package:

    git clone --depth 1 https://github.com/dscripka/piper-sample-generator /content/piper

It also needs `libespeak-ng1` on Linux.
"""

import glob
import os
import sys
import uuid

PIPER = os.environ.get('PIPER_PATH', '/content/piper')


def generate_clips(cfg) -> int:
    """Fill cfg.clip_dir up to cfg.n_gen_clips. Returns how many clips exist."""
    have = len(glob.glob(f'{cfg.clip_dir}/*.wav'))
    need = cfg.n_gen_clips - have
    if need <= 0:
        return have

    if PIPER not in sys.path:
        sys.path.insert(0, PIPER)
    from generate_samples import generate_samples

    os.makedirs(cfg.clip_dir, exist_ok=True)
    generate_samples(text=[cfg.wake_phrase], max_samples=need, batch_size=200,
                     noise_scales=[0.85, 0.95, 1.05], noise_scale_ws=[0.85, 0.95],
                     length_scales=[0.8, 0.95, 1.1, 1.25], output_dir=cfg.clip_dir,
                     auto_reduce_batch_size=True,
                     file_names=[uuid.uuid4().hex + '.wav' for _ in range(need)])
    return len(glob.glob(f'{cfg.clip_dir}/*.wav'))
