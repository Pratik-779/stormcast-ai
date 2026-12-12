"""ConvLSTM-U-Net for multi-channel thunderstorm nowcasting.

Input:  (B, T_in, 6, H, W)
Output: (B, 1, H, W) logits (apply sigmoid only for probabilities).

The encoder extracts multi-scale features independently for every observed
frame.  A ConvLSTM integrates the bottleneck sequence, while the decoder uses
last-frame skips to retain fine spatial detail.  GroupNorm and GELU are stable
for the small batches typical of single-GPU training.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
from torch import Tensor, nn
import torch.nn.functional as F


def _groups(channels: int) -> int:
    """Choose a GroupNorm divisor no larger than eight."""
    for groups in (8, 4, 2, 1):
        if channels % groups == 0:
            return groups
    return 1


class DoubleConv(nn.Module):
    """Two 3x3 convolutions with normalization, GELU, and a residual path."""

    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False)
        self.norm1 = nn.GroupNorm(_groups(out_channels), out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False)
        self.norm2 = nn.GroupNorm(_groups(out_channels), out_channels)
        self.activation = nn.GELU()
        self.projection = (
            nn.Identity()
            if in_channels == out_channels
            else nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False)
        )

    def forward(self, x: Tensor) -> Tensor:
        residual = self.projection(x)
        x = self.activation(self.norm1(self.conv1(x)))
        x = self.norm2(self.conv2(x))
        return self.activation(x + residual)


class ConvLSTMCell(nn.Module):
    """Convolutional LSTM cell operating on ``(B,C,H,W)`` tensors."""

    def __init__(self, input_channels: int, hidden_channels: int, kernel_size: int = 3) -> None:
        super().__init__()
        self.hidden_channels = hidden_channels
        padding = kernel_size // 2
        self.gates = nn.Conv2d(
            input_channels + hidden_channels,
            4 * hidden_channels,
            kernel_size=kernel_size,
            padding=padding,
            bias=True,
        )
        self.norm = nn.GroupNorm(_groups(4 * hidden_channels), 4 * hidden_channels)

    def forward(self, x: Tensor, state: tuple[Tensor, Tensor] | None = None) -> tuple[Tensor, Tensor]:
        batch, _, height, width = x.shape
        if state is None:
            h = x.new_zeros(batch, self.hidden_channels, height, width)
            c = x.new_zeros(batch, self.hidden_channels, height, width)
        else:
            h, c = state
        gates = self.norm(self.gates(torch.cat((x, h), dim=1)))
        input_gate, forget_gate, output_gate, candidate = gates.chunk(4, dim=1)
        c = torch.sigmoid(forget_gate) * c + torch.sigmoid(input_gate) * torch.tanh(candidate)
        h = torch.sigmoid(output_gate) * torch.tanh(c)
        return h, c


class TemporalConvLSTM(nn.Module):
    """Run a ConvLSTM over ``(B,T,C,H,W)`` and return its final hidden state."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.cell = ConvLSTMCell(channels, channels)

    def forward(self, sequence: Tensor) -> Tensor:
        if sequence.ndim != 5:
            raise ValueError(f"Expected (B,T,C,H,W), got {tuple(sequence.shape)}")
        state: tuple[Tensor, Tensor] | None = None
        for time_index in range(sequence.shape[1]):
            state = self.cell(sequence[:, time_index], state)
        return state[0]  # type: ignore[index]


class UpBlock(nn.Module):
    """Transpose-convolution upsampling followed by a skip-connection fusion."""

    def __init__(self, in_channels: int, skip_channels: int, out_channels: int) -> None:
        super().__init__()
        self.up = nn.ConvTranspose2d(in_channels, out_channels, kernel_size=2, stride=2)
        self.fuse = DoubleConv(out_channels + skip_channels, out_channels)

    def forward(self, x: Tensor, skip: Tensor) -> Tensor:
        x = self.up(x)
        # This also makes the module safe for non-power-of-two input grids.
        if x.shape[-2:] != skip.shape[-2:]:
            x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        return self.fuse(torch.cat((skip, x), dim=1))


class ConvLSTMUNet(nn.Module):
    """Four-level U-Net with a temporal ConvLSTM at its bottleneck."""

    def __init__(self, in_channels: int = 6, base_channels: int = 32) -> None:
        super().__init__()
        if in_channels <= 0 or base_channels < 8:
            raise ValueError("in_channels must be positive and base_channels >= 8")
        self.in_channels = in_channels
        self.base_channels = base_channels
        b = base_channels
        self.enc1 = DoubleConv(in_channels, b)       # H, W
        self.enc2 = DoubleConv(b, b * 2)             # H/2, W/2
        self.enc3 = DoubleConv(b * 2, b * 4)         # H/4, W/4
        self.enc4 = DoubleConv(b * 4, b * 8)         # H/8, W/8
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.temporal = TemporalConvLSTM(b * 8)

        self.dec3 = UpBlock(b * 8, b * 4, b * 4)
        self.dec2 = UpBlock(b * 4, b * 2, b * 2)
        self.dec1 = UpBlock(b * 2, b, b)
        self.head = nn.Sequential(
            nn.Conv2d(b, b // 2, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv2d(b // 2, 1, kernel_size=1),
        )

    def forward(self, x: Tensor) -> Tensor:
        """Encode all frames, integrate time, and decode to full-resolution logits."""
        if x.ndim != 5:
            raise ValueError(f"Expected input (B,T,C,H,W), got {tuple(x.shape)}")
        batch, time, channels, height, width = x.shape
        if channels != self.in_channels:
            raise ValueError(f"Expected {self.in_channels} channels, got {channels}")
        if height < 8 or width < 8:
            raise ValueError("H and W must be at least 8 for three downsampling levels")

        # Merge batch and time for efficient frame-wise encoding: (B*T,C,H,W).
        frames = x.reshape(batch * time, channels, height, width)
        skip1 = self.enc1(frames)
        skip2 = self.enc2(self.pool(skip1))
        skip3 = self.enc3(self.pool(skip2))
        bottleneck = self.enc4(self.pool(skip3))

        # Restore the time axis for temporal memory: (B,T,8b,H/8,W/8).
        bottleneck = bottleneck.reshape(batch, time, *bottleneck.shape[1:])
        memory = self.temporal(bottleneck)

        # Last observed-frame skips preserve the current storm's fine structure.
        last = slice(batch * (time - 1), batch * time)
        decoded = self.dec3(memory, skip3[last])
        decoded = self.dec2(decoded, skip2[last])
        decoded = self.dec1(decoded, skip1[last])
        logits = self.head(decoded)
        # Guard against odd-sized grids after the final upsampling operation.
        if logits.shape[-2:] != (height, width):
            logits = F.interpolate(logits, size=(height, width), mode="bilinear", align_corners=False)
        return logits

    @torch.no_grad()
    def predict_proba(self, x: Tensor) -> Tensor:
        """Return sigmoid probabilities with the same spatial shape as the input."""
        was_training = self.training
        self.eval()
        probabilities = torch.sigmoid(self.forward(x))
        if was_training:
            self.train()
        return probabilities


def count_parameters(model: nn.Module, *, trainable_only: bool = True) -> int:
    """Count model parameters, excluding frozen parameters by default."""
    return sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad or not trainable_only)


def load_checkpoint(path: str | Path, map_location: str | torch.device = "cpu") -> dict[str, Any]:
    """Load a local training checkpoint across PyTorch 2.x versions."""
    try:
        return torch.load(path, map_location=map_location, weights_only=False)
    except TypeError:  # PyTorch versions before the weights_only argument
        return torch.load(path, map_location=map_location)


def model_from_checkpoint(
    checkpoint: dict[str, Any], *, device: str | torch.device = "cpu"
) -> ConvLSTMUNet:
    """Reconstruct a ConvLSTM-UNet from checkpoint metadata and load its weights."""
    config = checkpoint.get("model_config", {"in_channels": 6, "base_channels": 32})
    model = ConvLSTMUNet(**config)
    state = checkpoint.get("model_state", checkpoint.get("model_state_dict"))
    if state is None:
        raise KeyError("Checkpoint does not contain model_state")
    model.load_state_dict(state)
    return model.to(device).eval()
