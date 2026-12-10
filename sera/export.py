"""ONNX export. The runtime wants a 0-1 score, so sigmoid goes inside the graph."""

import os

import torch
import torch.nn as nn


class WithSigmoid(nn.Module):
    def __init__(self, m):
        super().__init__()
        self.m = m

    def forward(self, x):
        return torch.sigmoid(self.m(x))


def export(net, cfg, dev: str = 'cpu') -> str:
    os.makedirs(os.path.dirname(cfg.model_out) or '.', exist_ok=True)
    path = cfg.model_out
    torch.onnx.export(WithSigmoid(net.eval()), torch.zeros(1, 16, 96, device=dev),
                      path, input_names=['input'], output_names=['output'],
                      opset_version=13, dynamo=False)
    print(path, round(os.path.getsize(path) / 1024, 1), 'KB')
    return path
