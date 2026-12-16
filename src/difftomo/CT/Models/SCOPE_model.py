import math

import torch
import torch.nn as nn


class HashEncoding2D(nn.Module):
    """
    Multi-resolution hash encoding (Muller et al., Instant-NGP) for 2D coordinates in [0, 1]^2.

    Level l has resolution N_l = floor(N_min * b^l). If a level fits inside the hash table
    ((N_l + 1)^2 <= T) it is stored densely, otherwise it is hashed into T entries.
    Each level gives an F-dim feature (bilinear interpolation of the 4 surrounding vertices);
    the L features are concatenated -> output dim L * F.

    Paper hyper-parameters: L = 8, F = 8, N_min = 2, b = 2.
    The paper lists T = 2^24, which would be ~4 GB of parameters for a 2D image whose finest
    level only has 257^2 vertices, so the default here is 2^19 (raise it if you need to).
    """

    PRIMES = (1, 2654435761)

    def __init__(self, n_levels=8, n_features=8, log2_hashmap_size=19,
                 base_resolution=2, per_level_scale=2.0):
        super().__init__()
        self.n_levels = n_levels
        self.n_features = n_features
        self.hashmap_size = 2 ** log2_hashmap_size
        self.out_dim = n_levels * n_features

        self.resolutions, self.dense, tables = [], [], []
        for level in range(n_levels):
            res = int(math.floor(base_resolution * per_level_scale ** level))
            is_dense = (res + 1) ** 2 <= self.hashmap_size
            size = (res + 1) ** 2 if is_dense else self.hashmap_size
            tables.append(nn.Parameter(torch.empty(size, n_features).uniform_(-1e-4, 1e-4)))
            self.resolutions.append(res)
            self.dense.append(is_dense)
        self.tables = nn.ParameterList(tables)

    def _index(self, ix, iy, level):
        if self.dense[level]:
            return iy * (self.resolutions[level] + 1) + ix
        return ((ix * self.PRIMES[0]) ^ (iy * self.PRIMES[1])) & (self.hashmap_size - 1)

    def forward(self, x):
        """x: (N, 2) in [0, 1]  ->  (N, L * F)"""
        x = x.clamp(0.0, 1.0)
        feats = []
        for level, table in enumerate(self.tables):
            res = self.resolutions[level]
            pos = x * res
            p0 = pos.floor().long().clamp(0, res - 1)
            frac = pos - p0.float()

            out = 0.0
            for dx in (0, 1):
                wx = frac[:, 0] if dx else 1.0 - frac[:, 0]
                for dy in (0, 1):
                    wy = frac[:, 1] if dy else 1.0 - frac[:, 1]
                    idx = self._index(p0[:, 0] + dx, p0[:, 1] + dy, level)
                    out = out + (wx * wy)[:, None] * table[idx]
            feats.append(out)
        return torch.cat(feats, dim=-1)


class MLPSCOPE(nn.Module):
    """
    Implicit function f_Theta: (x, y) -> intensity.

    Hash encoding followed by an MLP. With the paper's settings (hidden_dim=64, num_layers=3)
    this is two hidden layers of 64 + ReLU and a sigmoid output layer.

    Args:
        input_dim:  coordinate dimension (2 for a 2D image; the hash encoding is 2D only)
        hidden_dim: width of the hidden layers (paper: 64)
        output_dim: output channels (1 for CT)
        num_layers: total number of Linear layers (paper: 3)
        sigmoid_output: apply a sigmoid to the output (paper: yes, image is in [0, 1])
        remaining args: hash-encoding settings
    """

    def __init__(self, input_dim=2, hidden_dim=64, output_dim=1, num_layers=3,
                 sigmoid_output=True, n_levels=8, n_features=8, log2_hashmap_size=19,
                 base_resolution=2, per_level_scale=2.0):
        super(MLPSCOPE, self).__init__()
        assert input_dim == 2, "HashEncoding2D only supports 2D coordinates"

        self.encoding = HashEncoding2D(n_levels, n_features, log2_hashmap_size,
                                       base_resolution, per_level_scale)

        layers = []
        layers.append(nn.Linear(self.encoding.out_dim, hidden_dim))
        layers.append(nn.ReLU())
        for _ in range(num_layers - 2):
            layers.append(nn.Linear(hidden_dim, hidden_dim))
            layers.append(nn.ReLU())
        layers.append(nn.Linear(hidden_dim, output_dim))
        if sigmoid_output:
            layers.append(nn.Sigmoid())
        self.network = nn.Sequential(*layers)

    def forward(self, x):
        """x: (N, 2) coordinates in [0, 1]^2 -> (N, output_dim)"""
        return self.network(self.encoding(x))