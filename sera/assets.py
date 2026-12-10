"""Download the big shared files: feature corpus and false-positive benchmark.

Both live on HuggingFace. Neither is committed to the repo (17 GB).
"""

import os
import subprocess

HF = 'https://huggingface.co/datasets/davidscripka/openwakeword_features/resolve/main'

SOURCES = {
    # ~17 GB of 16-frame features from ~2000 hours of internet speech
    f'{HF}/openwakeword_features_ACAV100M_2000_hrs_16bit.npy': 5_000,
    # 11 hours of real speech, used only to count false triggers
    f'{HF}/validation_set_features.npy': 50,
}


def fetch(url: str, dst: str, min_mb: float) -> None:
    """Download unless a big enough file is already there."""
    if os.path.exists(dst) and os.path.getsize(dst) / 1e6 >= min_mb:
        return
    os.makedirs(os.path.dirname(dst) or '.', exist_ok=True)
    print('downloading', os.path.basename(dst), flush=True)
    subprocess.run(['curl', '-sL', '-o', dst, url], check=True)
    size_mb = os.path.getsize(dst) / 1e6
    assert size_mb >= min_mb, f'{dst} looks truncated ({size_mb:.1f} MB) - bad url?'


def download_shared(cfg) -> None:
    for url, min_mb in SOURCES.items():
        dst = cfg.corpus if 'ACAV100M' in url else cfg.benchmark
        fetch(url, dst, min_mb)
