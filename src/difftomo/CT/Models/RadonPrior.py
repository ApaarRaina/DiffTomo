import torch
import torch.nn as nn


class ConvBlock(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size=kernel_size,
                stride=stride,
                padding=kernel_size // 2,
            ),
            nn.BatchNorm2d(out_channels),
            nn.LeakyReLU(inplace=True),
        )

    def forward(self, x):
        return self.net(x)


def up(in_channels, out_channels):
    return nn.ConvTranspose2d(
        in_channels,
        out_channels,
        kernel_size=3,
        stride=2,
        padding=1,
        output_padding=1,
    )


class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            ConvBlock(1, 8, stride=2),
            ConvBlock(8, 8),
            ConvBlock(8, 16, stride=2),
            ConvBlock(16, 16),
            ConvBlock(16, 32, stride=2),
            ConvBlock(32, 32),
            ConvBlock(32, 64, stride=2),
            ConvBlock(64, 64),
            ConvBlock(64, 128, stride=2),
            ConvBlock(128, 128),
        )

    def forward(self, x):
        return self.net(x)


class Decoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            ConvBlock(128, 128),
            ConvBlock(128, 128, kernel_size=1),
            up(128, 64),
            ConvBlock(64, 64),
            ConvBlock(64, 64, kernel_size=1),
            up(64, 32),
            ConvBlock(32, 32),
            ConvBlock(32, 32, kernel_size=1),
            up(32, 16),
            ConvBlock(16, 16),
            ConvBlock(16, 16, kernel_size=1),
            up(16, 8),
            ConvBlock(8, 8),
            ConvBlock(8, 8, kernel_size=1),
            up(8, 1),
            nn.Conv2d(1, 1, kernel_size=1),
            nn.Sigmoid(),
        )

    def forward(self, x):
        return self.net(x)


class PriorModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            Encoder(),
            nn.Conv2d(128, 128, kernel_size=1),
            Decoder(),
        )

    def forward(self, x):
        return self.net(x)