"""Two numbers matter: recall on your voice, false triggers per hour.

The benchmark is 11 hours of ordinary speech with no wake word in it, so every
window above the threshold is a false trigger. The rolling average matches what
the live detector does.
"""

import numpy as np
import torch


@torch.no_grad()
def score(net, arr, dev: str, bs: int = 16384) -> np.ndarray:
    net.eval().to(dev)          # Lightning hands the model back on CPU after fit
    return np.concatenate([
        torch.sigmoid(net(torch.as_tensor(arr[i:i+bs], device=dev).float())).squeeze(1).cpu().numpy()
        for i in range(0, len(arr), bs)])


def benchmark_scores(net, cfg, dev: str) -> np.ndarray:
    v = np.load(cfg.benchmark)
    w = np.lib.stride_tricks.sliding_window_view(v, 16, axis=0).transpose(0, 2, 1)
    return score(net, np.ascontiguousarray(w), dev)


def report(net, rp_test, cfg, dev: str) -> None:
    rolled = np.convolve(benchmark_scores(net, cfg, dev),
                         np.ones(cfg.smooth_k) / cfg.smooth_k, mode='same')
    per_take = score(net, rp_test, dev).reshape(len(rp_test) // 16, 16)   # take, its windows
    print(f'{"th":>5}  {"recall":>7}  {"false fires/hr":>15}')
    for th in (0.9, 0.95, cfg.threshold, 0.99):
        recall = (per_take.max(1) > th).mean() * 100
        per_hour = (rolled > th).sum() / cfg.benchmark_hours
        print(f'{th:5.2f}  {recall:6.1f}%  {per_hour:15.2f}')
