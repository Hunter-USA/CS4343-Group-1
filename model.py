"""
Combines the time and frequency regularization techniques aimed at the baseline's overfitting:

  - spatial_dropout: nn.Dropout2d after each conv block (drops whole feature maps)
  - freq_mask / time_mask: SpecAugment-style masking of random mel bands / frame spans, applied as
    the first layer and only in training mode

Both default to off, so GenreCNN() with default arguments is identical to the baseline model.

Input:  (batch, 1, n_mels, time), e.g. (32, 1, 128, 129) for a 3-second segment.
Output: (batch, n_classes) raw logits. We use nn.CrossEntropyLoss, which applies softmax itself.

"""

import torch
from torch import nn


class SpecMask(nn.Module):
    """Zero out random frequency bands and time spans of each sample, in training mode only.

    Args:
        freq_width: Max width (mel bins) of each frequency mask; 0 disables frequency masking
        time_width: Max width (frames) of each time mask; 0 disables time masking
        n_masks: Number of frequency masks and of time masks per sample
    """

    def __init__(self, freq_width: int = 0, time_width: int = 0, n_masks: int = 2) -> None:
        super().__init__()
        self.freq_width, self.time_width, self.n_masks = freq_width, time_width, n_masks

    def _keep(self, batch: int, size: int, max_width: int, x: torch.Tensor) -> torch.Tensor:
        """(batch, size) tensor: 0 inside any of n_masks random spans of width U[0, max_width], else 1."""
        max_width = min(max_width, size)
        width = torch.randint(0, max_width + 1, (batch, self.n_masks, 1), device=x.device)
        start = (torch.rand(batch, self.n_masks, 1, device=x.device) * (size - width + 1)).long()
        pos = torch.arange(size, device=x.device)
        masked = ((pos >= start) & (pos < start + width)).any(dim=1)
        return (~masked).to(x.dtype)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not self.training or (self.freq_width == 0 and self.time_width == 0):
            return x
        batch, _, n_freq, n_time = x.shape
        if self.freq_width > 0:
            x = x * self._keep(batch, n_freq, self.freq_width, x)[:, None, :, None]
        if self.time_width > 0:
            x = x * self._keep(batch, n_time, self.time_width, x)[:, None, None, :]
        return x


class ConvBlock(nn.Module):
    """3x3 conv -> (BatchNorm) -> ReLU -> 2x2 max pool -> (Dropout2d)"""

    def __init__(
        self, in_channels: int, out_channels: int, use_batchnorm: bool = True, spatial_dropout: float = 0.0
    ) -> None:
        super().__init__()
        layers: list[nn.Module] = [
            # bias is redundant when BatchNorm follows, since BN has its own shift
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=not use_batchnorm)
        ]
        if use_batchnorm:
            layers.append(nn.BatchNorm2d(out_channels))
        layers += [nn.ReLU(inplace=True), nn.MaxPool2d(2)]
        if spatial_dropout > 0:
            layers.append(nn.Dropout2d(spatial_dropout))
        self.block = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class GenreCNN(nn.Module):
    """(SpecMask) -> four conv blocks (filters doubling) -> global average pool -> FC layer -> logits.

    Args:
        n_classes: Num genres (8 for FMA-small)
        base_filters: Filters in the first block; each later block doubles it (32, 64, 128, 256)
        n_blocks: Num conv blocks
        hidden_units: Size of the fully connected layer before the output
        dropout: Dropout probability in the classifier head
        use_batchnorm: Whether conv blocks include BatchNorm (meant for RQ2)
        spatial_dropout: Dropout2d probability after each conv block (0 = off)
        freq_mask: Max width in mel bins of each training-time frequency mask (0 = off)
        time_mask: Max width in frames of each training-time time mask (0 = off)
        n_masks: Number of frequency masks and of time masks per sample
    """

    def __init__(
        self,
        n_classes: int = 8,
        base_filters: int = 32,
        n_blocks: int = 4,
        hidden_units: int = 128,
        dropout: float = 0.5,
        use_batchnorm: bool = True,
        spatial_dropout: float = 0.0,
        freq_mask: int = 0,
        time_mask: int = 0,
        n_masks: int = 2,
    ) -> None:
        super().__init__()
        self.spec_mask = SpecMask(freq_mask, time_mask, n_masks)
        channels = [1] + [base_filters * 2**i for i in range(n_blocks)]
        self.features = nn.Sequential(
            *(ConvBlock(channels[i], channels[i + 1], use_batchnorm, spatial_dropout) for i in range(n_blocks))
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
        x = self.spec_mask(x)
        x = self.features(x)
        x_avg = self.avg_pool(x)
        x_max = self.max_pool(x)
        x = torch.cat([x_avg, x_max], dim=1)
        return self.classifier(x)


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


if __name__ == "__main__":
    model = GenreCNN()
    model.eval()
    print(f"Default (= baseline) trainable parameters: {count_parameters(model):,}")

    x = torch.randn(2, 1, 128, 129)  # 3-second segment, 128 mel bins
    for n_mels, frames, label in [(128, 129, "3 s"), (128, 43, "1 s"), (128, 646, "15 s"), (64, 129, "64 mel bins")]:
        out = model(torch.randn(2, 1, n_mels, frames))
        print(f"{label:>12} input {(1, n_mels, frames)} -> {tuple(out.shape)}")

    reg = GenreCNN(spatial_dropout=0.1, freq_mask=24, time_mask=20)
    print(f"Regularized variant: {count_parameters(reg):,} params (regularizers add none)")
