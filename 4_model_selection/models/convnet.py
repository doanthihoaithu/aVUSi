# ConvNet selector, copied from 3-MSAD models/model/convnet.py (MSAD, Sylligardos & Boniol, MIT licence,
# https://github.com/boniolp/MSAD); unchanged except formatting.
import numpy as np
import torch.nn as nn


class ConvNet(nn.Module):
    def __init__(self, original_length, num_blocks=5, kernel_size=3, padding=1, original_dim=1, num_classes=12):
        super().__init__()
        self.num_class = num_classes
        dims = [original_dim] + list(2 ** np.arange(6, 6 + num_blocks))
        dims = [int(min(x, 256)) for x in dims]
        layers = []
        for i in range(num_blocks):
            layers += [nn.Conv1d(dims[i], dims[i + 1], kernel_size=kernel_size, padding=padding),
                       nn.BatchNorm1d(dims[i + 1]), nn.ReLU()]
        layers += [nn.Conv1d(dims[-1], dims[-1], kernel_size=kernel_size, padding=padding), nn.ReLU()]
        self.layers = nn.Sequential(*layers)
        self.GAP = nn.AvgPool1d(original_length)
        self.fc1 = nn.Sequential(nn.Linear(dims[-1], num_classes))

    def forward(self, x):
        out = self.GAP(self.layers(x))
        return self.fc1(out.reshape(out.size(0), -1))
