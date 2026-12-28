"""Custom Wasel AI Handwriting Recognition Architectures (PyTorch).

Model A: OnlineHTRNet (1D-CNN + BiLSTM + CTC) for stroke trajectories (B, T, F).
Model B: LiteCRNN (Depthwise-Separable Conv2d + Conv1d/BiLSTM + CTC) for images (B, 1, 64, W).
Model C: LateFusionCTCDecoder (NumPy logit/hypothesis fusion after A & B are evaluated).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Tuple

import numpy as np

try:
    import torch
    from torch import nn
    HAS_TORCH = True
except Exception:
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]
    HAS_TORCH = False


@dataclass
class OnlineModelConfig:
    input_dim: int = 11  # [x_norm, y_norm, dx, dy, dt, vx, vy, ax, ay, pen_lift, stroke_start]
    num_classes: int = 128
    cnn_channels: Tuple[int, int] = (64, 128)
    hidden: int = 128
    lstm_layers: int = 2
    dropout: float = 0.2
    target_len: int = 192  # Abation candidates: 128, 192, 256, 384

    def to_dict(self) -> dict:
        d = asdict(self)
        d["cnn_channels"] = list(self.cnn_channels)
        return d


@dataclass
class ImageModelConfig:
    num_classes: int = 128
    height: int = 64
    channels: Tuple[int, int, int, int] = (16, 32, 64, 128)
    hidden: int = 128
    seq: str = "conv"  # "conv" (static INT8 friendly) or "lstm" (BiLSTM)
    seq_layers: int = 2
    dropout: float = 0.2

    def to_dict(self) -> dict:
        d = asdict(self)
        d["channels"] = list(self.channels)
        return d


if HAS_TORCH:
    class OnlineHTRNet(nn.Module):
        """Model A: 1D-CNN + BiLSTM + CTC for online stroke trajectories."""

        def __init__(self, cfg: OnlineModelConfig) -> None:
            super().__init__()
            self.cfg = cfg
            c1, c2 = cfg.cnn_channels
            self.conv = nn.Sequential(
                nn.Conv1d(cfg.input_dim, c1, kernel_size=5, padding=2, bias=False),
                nn.BatchNorm1d(c1),
                nn.ReLU(inplace=True),
                nn.Dropout(cfg.dropout * 0.5),
                nn.Conv1d(c1, c2, kernel_size=3, padding=1, bias=False),
                nn.BatchNorm1d(c2),
                nn.ReLU(inplace=True),
            )
            self.lstm = nn.LSTM(
                input_size=c2,
                hidden_size=cfg.hidden,
                num_layers=cfg.lstm_layers,
                bidirectional=True,
                batch_first=True,
                dropout=cfg.dropout if cfg.lstm_layers > 1 else 0.0,
            )
            self.drop = nn.Dropout(cfg.dropout)
            self.head = nn.Linear(cfg.hidden * 2, cfg.num_classes)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            # x: (B, T, F) -> logits: (B, T, num_classes)
            f = self.conv(x.transpose(1, 2)).transpose(1, 2)
            f, _ = self.lstm(f)
            return self.head(self.drop(f))


    def _conv_bn_relu(cin: int, cout: int, stride: int = 1) -> nn.Sequential:
        return nn.Sequential(
            nn.Conv2d(cin, cout, 3, stride=stride, padding=1, bias=False),
            nn.BatchNorm2d(cout),
            nn.ReLU(inplace=True),
        )


    def _sep_conv_bn_relu(cin: int, cout: int) -> nn.Sequential:
        return nn.Sequential(
            nn.Conv2d(cin, cin, 3, padding=1, groups=cin, bias=False),
            nn.BatchNorm2d(cin),
            nn.ReLU(inplace=True),
            nn.Conv2d(cin, cout, 1, bias=False),
            nn.BatchNorm2d(cout),
            nn.ReLU(inplace=True),
        )


    class _TemporalConvBlock(nn.Module):
        def __init__(self, dim: int, kernel: int, dilation: int, dropout: float) -> None:
            super().__init__()
            self.conv = nn.Conv1d(
                dim, dim, kernel,
                padding=dilation * (kernel // 2),
                dilation=dilation,
                bias=False,
            )
            self.bn = nn.BatchNorm1d(dim)
            self.act = nn.ReLU(inplace=True)
            self.drop = nn.Dropout(dropout)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x + self.drop(self.act(self.bn(self.conv(x))))


    class LiteCRNN(nn.Module):
        """Model B: Lightweight Mobile-friendly CRNN + CTC for grayscale line images."""

        def __init__(self, cfg: ImageModelConfig) -> None:
            super().__init__()
            if cfg.height % 16 != 0:
                raise ValueError("Image height must be divisible by 16.")
            self.cfg = cfg
            c1, c2, c3, c4 = cfg.channels
            self.cnn = nn.Sequential(
                _conv_bn_relu(1, c1, stride=2),                        # H/2,  W/2
                _sep_conv_bn_relu(c1, c2), nn.MaxPool2d(2),            # H/4,  W/4
                _sep_conv_bn_relu(c2, c3), _sep_conv_bn_relu(c3, c3), nn.MaxPool2d((2, 1)),  # H/8
                _sep_conv_bn_relu(c3, c4), _sep_conv_bn_relu(c4, c4), nn.MaxPool2d((2, 1)),  # H/16
            )
            self.proj = nn.Linear(c4 * (cfg.height // 16), cfg.hidden)
            self.drop = nn.Dropout(cfg.dropout)
            if cfg.seq == "lstm":
                self.seq = nn.LSTM(
                    cfg.hidden, cfg.hidden,
                    num_layers=cfg.seq_layers,
                    bidirectional=True,
                    batch_first=True,
                    dropout=cfg.dropout if cfg.seq_layers > 1 else 0.0,
                )
                out_dim = cfg.hidden * 2
            else:
                dilations = [1, 2, 4] * cfg.seq_layers
                self.seq = nn.Sequential(*[_TemporalConvBlock(cfg.hidden, 5, d, cfg.dropout) for d in dilations])
                out_dim = cfg.hidden
            self.head = nn.Linear(out_dim, cfg.num_classes)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            # x: (B, 1, H, W) -> logits: (B, W // 4, num_classes)
            f = self.cnn(x)
            f = f.permute(0, 3, 1, 2).flatten(2)
            f = self.drop(torch.relu(self.proj(f)))
            if self.cfg.seq == "lstm":
                f, _ = self.seq(f)
            else:
                f = self.seq(f.transpose(1, 2)).transpose(1, 2)
            return self.head(self.drop(f))


def fuse_ctc_logits(
    image_logits: np.ndarray,
    online_logits: np.ndarray,
    w_image: float = 0.5,
) -> np.ndarray:
    """Model C (Stage 1): CTC log-prob late fusion with time-axis linear alignment.

    Inputs:
      image_logits:  (T_img, C)
      online_logits: (T_onl, C)
    Returns:
      fused_log_probs: (T_out, C)
    """
    if image_logits.shape[1] != online_logits.shape[1]:
        raise ValueError("Both models must share the exact same charset class dimension C.")

    def _log_softmax_np(a: np.ndarray) -> np.ndarray:
        m = a.max(axis=-1, keepdims=True)
        return a - m - np.log(np.exp(a - m).sum(axis=-1, keepdims=True))

    lp_img = _log_softmax_np(image_logits.astype(np.float32))
    lp_onl = _log_softmax_np(online_logits.astype(np.float32))

    t_out = max(lp_img.shape[0], lp_onl.shape[0])
    if lp_img.shape[0] != t_out:
        idx = np.linspace(0, lp_img.shape[0] - 1, t_out)
        lp_img = np.stack([np.interp(idx, np.arange(lp_img.shape[0]), lp_img[:, c]) for c in range(lp_img.shape[1])], axis=-1)
    if lp_onl.shape[0] != t_out:
        idx = np.linspace(0, lp_onl.shape[0] - 1, t_out)
        lp_onl = np.stack([np.interp(idx, np.arange(lp_onl.shape[0]), lp_onl[:, c]) for c in range(lp_onl.shape[1])], axis=-1)

    w_onl = 1.0 - w_image
    return (w_image * lp_img + w_onl * lp_onl).astype(np.float32)
