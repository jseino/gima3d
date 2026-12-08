"""過去原稿の単一物性ResidualMLP/BlockResidualMLPを再現する比較モデル。"""
from __future__ import annotations

import torch
from torch import nn


class DenseBlock(nn.Module):
    """前置LayerNormの残差枝。plain型は同じ枝から加算経路だけを除く。"""

    def __init__(self, width: int, dropout: float, residual: bool):
        super().__init__()
        self.residual = bool(residual)
        self.branch = nn.Sequential(
            nn.LayerNorm(width), nn.Linear(width, 2 * width), nn.SiLU(), nn.Dropout(dropout),
            nn.Linear(2 * width, width), nn.Dropout(dropout))

    def forward(self, x):
        y = self.branch(x)
        return x + y if self.residual else y


class DescriptorMLP(nn.Module):
    """指定された物性を予測。群別構成の新規性は主張しない。"""

    def __init__(self, n_inputs: int, n_outputs: int, family: str, groups: dict,
                 width: int = 512, depth: int = 6, dropout: float = 0.08,
                 group_width: int = 64):
        super().__init__()
        if family not in ('mlp', 'residual_flat', 'residual_block'):
            raise ValueError('ニューラルネットワークの種類が不正です。')
        self.family = family
        self.group_names = []
        self.group_encoders = nn.ModuleList()
        if family == 'residual_block':
            for k, (name, indices) in enumerate(groups.items()):
                if not indices:
                    continue
                self.group_names.append(name)
                self.register_buffer('group_indices_' + str(k), torch.tensor(indices, dtype=torch.long))
                self.group_encoders.append(nn.Sequential(
                    nn.Linear(len(indices), group_width), nn.SiLU(), nn.LayerNorm(group_width)))
            self._group_buffer_names = [
                'group_indices_' + str(k) for k, (_, ids) in enumerate(groups.items()) if ids]
            if not self.group_encoders:
                raise ValueError('群別モデルの入力群が空です。')
            self.group_gate_logits = nn.Parameter(torch.zeros(len(self.group_encoders)))
            encoded_size = len(self.group_encoders) * group_width
        else:
            self._group_buffer_names = []
            self.register_parameter('group_gate_logits', None)
            encoded_size = n_inputs
        self.input_layer = nn.Sequential(nn.Linear(encoded_size, width), nn.SiLU(), nn.LayerNorm(width))
        self.blocks = nn.Sequential(*[
            DenseBlock(width, dropout, residual=family != 'mlp') for _ in range(depth)])
        self.output_layer = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, max(1, width // 2)),
                                          nn.SiLU(), nn.Linear(max(1, width // 2), n_outputs))

    def forward(self, x):
        if self.family == 'residual_block':
            gates = torch.sigmoid(self.group_gate_logits)
            x = torch.cat([gates[k] * encoder(torch.index_select(x, 1, getattr(self, name)))
                           for k, (encoder, name) in enumerate(zip(self.group_encoders, self._group_buffer_names))], dim=1)
        return self.output_layer(self.blocks(self.input_layer(x)))


def parameter_count(model) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
