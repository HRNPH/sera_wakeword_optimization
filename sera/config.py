"""Every knob in one place."""

from dataclasses import dataclass


@dataclass
class Config:
    # where things live
    work_dir: str = 'work'
    clip_dir: str = 'work/clips/pos'
    feat_dir: str = 'work/feat'
    data_dir: str = 'data'
    corpus: str = 'work/ACAV100M.npy'
    benchmark: str = 'work/validation_set_features.npy'
    model_out: str = 'models/oi_sera.onnx'

    # what we are teaching it
    wake_phrase: str = 'oi sera'
    base_head: str = 'hey_jarvis_v0.1.onnx'

    # data amounts
    clip_seconds: float = 2.0
    n_gen_clips: int = 6000     # TTS clips to create
    n_pos_gen: int = 400        # TTS positives actually trained on
    n_pos_real: int = 100       # your positive recordings
    n_neg_corpus: int = 800     # negatives from internet speech
    n_neg_real: int = 200       # your negative recordings
    n_recordings: int = 40      # how many takes you recorded
    test_frac: float = 0.3      # share of your takes held out for testing

    # training
    dropout: float = 0.5
    lr: float = 1e-4
    steps: int = 400
    seed: int = 0

    # runtime
    threshold: float = 0.95
    smooth_k: int = 5           # rolling average, same as the live detector
    benchmark_hours: int = 11
