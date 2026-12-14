"""A learned input adapter in front of the unchanged legacy portfolio BCE."""
import torch
from torch import nn


class ProjectedLegPool(nn.Module):
    def __init__(self, core, dimension, identity=False):
        super().__init__()
        self.core = core
        self.adapter = nn.Linear(dimension, 128)
        if identity:
            assert dimension == 128
            with torch.no_grad():
                self.adapter.weight.copy_(torch.eye(128))
                self.adapter.bias.zero_()

    def forward(self, x):
        return self.core(torch.cat((self.adapter(x[..., :-1]), x[..., -1:]), dim=-1))

    def freeze_input(self):
        self.adapter.requires_grad_(False)
        self.core.proj.requires_grad_(False)
