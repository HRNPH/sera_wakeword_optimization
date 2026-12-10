#!/usr/bin/env python3
"""Run the whole thing: assets -> clips -> features -> train -> report -> export.

    python scripts/train.py                 # with defaults from sera/config.py
    python scripts/train.py --steps 800     # any config field can be overridden
"""

import argparse
import os
import sys
from dataclasses import fields

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch

from sera import Config
from sera.assets import download_shared
from sera.data import training_sets
from sera.evaluate import report
from sera.export import export
from sera.features import generated_features
from sera.synth import generate_clips
from sera.train import train


def parse(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    for f in fields(Config):
        kind = type(f.default)
        p.add_argument(f'--{f.name.replace("_", "-")}', dest=f.name, type=kind,
                       default=f.default, help=f'(default: {f.default})')
    return p.parse_args(argv)


def main(argv=None) -> None:
    cfg = Config(**vars(parse(argv)))
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    print('device:', dev)

    for d in (cfg.clip_dir, cfg.feat_dir, cfg.data_dir, os.path.dirname(cfg.model_out)):
        os.makedirs(d, exist_ok=True)

    download_shared(cfg)
    print('clips:', generate_clips(cfg))
    print('generated features:', generated_features(cfg).shape)

    xp, xn, y, rp_test = training_sets(cfg, dev)
    print(f'train: {len(xp)} positive, {len(xn)} negative')
    print(f'test : {len(rp_test)//16} of your takes held out')

    net = train(cfg, xp, xn, y, dev)
    report(net, rp_test, cfg, dev)
    export(net, cfg, dev)


if __name__ == '__main__':
    main()
