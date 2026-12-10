"""The classifier head, and how to warm-start it from a shipped model.

openWakeWord's models are the same shape as ours, so their weights drop straight
in. Its head has already learned what "not the wake word" sounds like, which is
worth far more than a few hundred training samples.
"""

import os

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class SeraNet(nn.Module):
    """1536 -> 128 -> 128 -> 1, dropout after both blocks."""

    def __init__(self, dropout: float = 0.5):
        super().__init__()
        self.fc1 = nn.Linear(1536, 128); self.ln1 = nn.LayerNorm(128)
        self.fc2 = nn.Linear(128, 128);  self.ln2 = nn.LayerNorm(128)
        self.out = nn.Linear(128, 1)
        self.d1, self.d2 = nn.Dropout(dropout), nn.Dropout(dropout)

    def forward(self, x):
        x = x.flatten(1)
        x = self.d1(F.relu(self.ln1(self.fc1(x))))
        x = self.d2(F.relu(self.ln2(self.fc2(x))))
        return self.out(x)


# our module name -> openWakeWord's onnx initializer prefix
SHIPPED = {'fc1': 'model.1', 'ln1': 'model.2', 'fc2': 'model.4',
           'ln2': 'model.5', 'out': 'model.7'}


def warm_start(net: SeraNet, which: str = 'hey_jarvis_v0.1.onnx') -> SeraNet:
    """Copy a shipped head's weights in. Shapes are identical."""
    import onnx
    import openwakeword

    d = os.path.join(os.path.dirname(openwakeword.__file__), 'resources', 'models')
    init = {i.name: onnx.numpy_helper.to_array(i)
            for i in onnx.load(os.path.join(d, which)).graph.initializer}
    net.load_state_dict({f'{ours}.{w}': torch.from_numpy(np.array(init[f'{theirs}.{w}']))
                         for ours, theirs in SHIPPED.items()
                         for w in ('weight', 'bias')})
    return net
