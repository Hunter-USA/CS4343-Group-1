"""
CNN for music genre classification on log-mel spectrograms

Input:  (batch, 1, n_mels, time), e.g. (32, 1, 128, 129) for a 3-second segment.
Output: (batch, n_classes) raw logits. We use nn.CrossEntropyLoss, which applies softmax itself;
"""

import torch
from torch import nn


class ConvBlock(nn.Module):
    """3x3 conv -> (BatchNorm) -> ReLU -> 2x2 max pool as specified in our proposal"""

    def __init__(self, in_channels: int, out_channels: int, use_batchnorm: bool = True) -> None:
        super().__init__()
        layers: list[nn.Module] = [
            # bias is redundant when BatchNorm follows, since BN has its own shift
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=not use_batchnorm)
        ]
        if use_batchnorm:
            layers.append(nn.BatchNorm2d(out_channels))
        layers += [nn.ReLU(inplace=True), nn.MaxPool2d(2)]
        self.block = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class GenreCNN(nn.Module):
    """Four conv blocks (filters doubling) -> mean+max pool over time (keeping 4 frequency bands) -> FC layer -> logits.

    Args:
        n_classes: Num genres (8 for FMA-small)
        base_filters: Filters in the first block; each later block doubles it (32, 64, 128, 256)
        n_blocks: Num conv blocks
        hidden_units: Size of the fully connected layer before the output
        dropout: Dropout probability
        use_batchnorm: Whether conv blocks include BatchNorm (meant for RQ2)
    """

    def __init__(
        self,
        n_classes: int = 8,
        base_filters: int = 32,
        n_blocks: int = 4,
        hidden_units: int = 128,
        dropout: float = 0.5,
        use_batchnorm: bool = True,
    ) -> None:
        super().__init__()
        channels = [1] + [base_filters * 2**i for i in range(n_blocks)]
        self.features = nn.Sequential(
            *(ConvBlock(channels[i], channels[i + 1], use_batchnorm) for i in range(n_blocks))
        )
        n_freq_bands = 4
        self.avg_pool = nn.AdaptiveAvgPool2d((n_freq_bands, 1))
        self.max_pool = nn.AdaptiveMaxPool2d((n_freq_bands, 1))
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(2 * channels[-1] * n_freq_bands, hidden_units),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden_units, n_classes),
        )
        self._init_weights()

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, (nn.Conv2d, nn.Linear)):
                nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = torch.cat([self.avg_pool(x), self.max_pool(x)], dim=1)  # (B, 512, 4, 1)
        return self.classifier(x)


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


if __name__ == "__main__":
    model = GenreCNN()
    model.eval()
    print(f"Trainable parameters: {count_parameters(model):,}")

    x = torch.randn(2, 1, 128, 129)  # 3-second segment, 128 mel bins
    for i, block in enumerate(model.features, start=1):
        x = block(x)
        print(f"Conv {i}: {tuple(x.shape[1:])}")
    print(f"Logits: {tuple(model(torch.randn(2, 1, 128, 129)).shape)}")

    for n_mels, frames, label in [(128, 43, "1 s"), (128, 646, "15 s"), (64, 129, "64 mel bins")]:
        out = model(torch.randn(2, 1, n_mels, frames))
        print(f"{label:>12} input {(1, n_mels, frames)} -> {tuple(out.shape)}")

    no_bn = GenreCNN(use_batchnorm=False, dropout=0.0)
    print(f"No-BN/no-dropout variant: {count_parameters(no_bn):,} params, "
          f"output {tuple(no_bn(torch.randn(2, 1, 128, 129)).shape)}")
