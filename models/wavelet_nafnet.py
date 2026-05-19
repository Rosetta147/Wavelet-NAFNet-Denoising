from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional

import torch
import torch.nn as nn

from data.schemas import DenoiseOutput
from models.base import BaseDenoiser


class LayerNorm2d(nn.Module):
    """Channel-wise LayerNorm for 2D feature maps."""

    def __init__(self, channels: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(1, channels, 1, 1))
        self.bias = nn.Parameter(torch.zeros(1, channels, 1, 1))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        mean = x.mean(dim=1, keepdim=True)
        var = ((x - mean) ** 2).mean(dim=1, keepdim=True)
        x = (x - mean) / torch.sqrt(var + self.eps)
        return x * self.weight + self.bias


class SimpleGate(nn.Module):
    """Split channels into two halves and multiply them."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x1, x2 = x.chunk(2, dim=1)
        return x1 * x2


class NAFBlock(nn.Module):
    """NAFNet-style restoration block."""

    def __init__(
        self,
        channels: int,
        dw_expand: int = 2,
        ffn_expand: int = 2,
        dropout_rate: float = 0.0,
    ) -> None:
        super().__init__()

        dw_channels = channels * dw_expand
        ffn_channels = channels * ffn_expand

        self.norm1 = LayerNorm2d(channels)

        self.conv1 = nn.Conv2d(
            channels,
            dw_channels,
            kernel_size=1,
            stride=1,
            padding=0,
        )

        self.conv2 = nn.Conv2d(
            dw_channels,
            dw_channels,
            kernel_size=3,
            stride=1,
            padding=1,
            groups=dw_channels,
        )

        self.sg = SimpleGate()

        self.sca = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(
                dw_channels // 2,
                dw_channels // 2,
                kernel_size=1,
                stride=1,
                padding=0,
            ),
        )

        self.conv3 = nn.Conv2d(
            dw_channels // 2,
            channels,
            kernel_size=1,
            stride=1,
            padding=0,
        )

        self.dropout1 = nn.Dropout(dropout_rate) if dropout_rate > 0.0 else nn.Identity()
        self.beta = nn.Parameter(torch.zeros((1, channels, 1, 1)))

        self.norm2 = LayerNorm2d(channels)

        self.conv4 = nn.Conv2d(
            channels,
            ffn_channels,
            kernel_size=1,
            stride=1,
            padding=0,
        )

        self.conv5 = nn.Conv2d(
            ffn_channels // 2,
            channels,
            kernel_size=1,
            stride=1,
            padding=0,
        )

        self.dropout2 = nn.Dropout(dropout_rate) if dropout_rate > 0.0 else nn.Identity()
        self.gamma = nn.Parameter(torch.zeros((1, channels, 1, 1)))

    def forward(self, inp: torch.Tensor) -> torch.Tensor:
        x = self.norm1(inp)
        x = self.conv1(x)
        x = self.conv2(x)
        x = self.sg(x)
        x = x * self.sca(x)
        x = self.conv3(x)
        x = self.dropout1(x)

        y = inp + x * self.beta

        x = self.norm2(y)
        x = self.conv4(x)
        x = self.sg(x)
        x = self.conv5(x)
        x = self.dropout2(x)

        return y + x * self.gamma


class Downsample(nn.Module):
    """Downsample by 2 and double channels."""

    def __init__(self, in_channels: int) -> None:
        super().__init__()
        self.body = nn.Conv2d(
            in_channels,
            in_channels * 2,
            kernel_size=2,
            stride=2,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.body(x)


class Upsample(nn.Module):
    """Upsample by 2 and halve channels."""

    def __init__(self, in_channels: int) -> None:
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(
                in_channels,
                in_channels * 2,
                kernel_size=1,
                stride=1,
                padding=0,
            ),
            nn.PixelShuffle(2),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.body(x)


class NAFBranch(nn.Module):
    """
    U-shaped NAFNet branch.

    Used once for LL and once for concatenated LH/HL/HH.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        width: int,
        enc_blk_nums: tuple[int, ...],
        middle_blk_num: int,
        dec_blk_nums: tuple[int, ...],
        dropout_rate: float = 0.0,
    ) -> None:
        super().__init__()

        if len(enc_blk_nums) != len(dec_blk_nums):
            raise ValueError("enc_blk_nums and dec_blk_nums must have the same length.")

        self.intro = nn.Conv2d(
            in_channels,
            width,
            kernel_size=3,
            stride=1,
            padding=1,
        )

        self.ending = nn.Conv2d(
            width,
            out_channels,
            kernel_size=3,
            stride=1,
            padding=1,
        )

        self.encoders = nn.ModuleList()
        self.downs = nn.ModuleList()
        self.middle_blks = nn.Sequential()
        self.ups = nn.ModuleList()
        self.decoders = nn.ModuleList()

        channels = width

        for num_blocks in enc_blk_nums:
            self.encoders.append(
                nn.Sequential(
                    *[
                        NAFBlock(
                            channels,
                            dropout_rate=dropout_rate,
                        )
                        for _ in range(num_blocks)
                    ]
                )
            )
            self.downs.append(Downsample(channels))
            channels *= 2

        self.middle_blks = nn.Sequential(
            *[
                NAFBlock(
                    channels,
                    dropout_rate=dropout_rate,
                )
                for _ in range(middle_blk_num)
            ]
        )

        for num_blocks in dec_blk_nums:
            self.ups.append(Upsample(channels))
            channels //= 2

            self.decoders.append(
                nn.Sequential(
                    *[
                        NAFBlock(
                            channels,
                            dropout_rate=dropout_rate,
                        )
                        for _ in range(num_blocks)
                    ]
                )
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.intro(x)

        encoder_features: list[torch.Tensor] = []

        for encoder, down in zip(self.encoders, self.downs):
            x = encoder(x)
            encoder_features.append(x)
            x = down(x)

        x = self.middle_blks(x)

        for up, decoder, skip in zip(
            self.ups,
            self.decoders,
            reversed(encoder_features),
        ):
            x = up(x)
            x = x + skip
            x = decoder(x)

        return self.ending(x)


class HaarDWT(nn.Module):
    """2D Haar discrete wavelet transform."""

    def forward(
        self,
        x: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:

        if x.shape[-2] % 2 != 0 or x.shape[-1] % 2 != 0:
            raise ValueError("Input height and width must be even for Haar DWT.")

        x00 = x[:, :, 0::2, 0::2]
        x01 = x[:, :, 0::2, 1::2]
        x10 = x[:, :, 1::2, 0::2]
        x11 = x[:, :, 1::2, 1::2]

        ll = (x00 + x01 + x10 + x11) * 0.5
        lh = (x00 - x01 + x10 - x11) * 0.5
        hl = (x00 + x01 - x10 - x11) * 0.5
        hh = (x00 - x01 - x10 + x11) * 0.5

        return ll, lh, hl, hh


class HaarIDWT(nn.Module):
    """2D Haar inverse discrete wavelet transform."""

    def forward(
        self,
        ll: torch.Tensor,
        lh: torch.Tensor,
        hl: torch.Tensor,
        hh: torch.Tensor,
    ) -> torch.Tensor:

        x00 = (ll + lh + hl + hh) * 0.5
        x01 = (ll - lh + hl - hh) * 0.5
        x10 = (ll + lh - hl - hh) * 0.5
        x11 = (ll - lh - hl + hh) * 0.5

        b, c, h, w = ll.shape

        out = torch.zeros(
            b,
            c,
            h * 2,
            w * 2,
            device=ll.device,
            dtype=ll.dtype,
        )

        out[:, :, 0::2, 0::2] = x00
        out[:, :, 0::2, 1::2] = x01
        out[:, :, 1::2, 0::2] = x10
        out[:, :, 1::2, 1::2] = x11

        return out


@dataclass
class WaveletDebugOutput:
    input_subbands: Optional[Dict[str, torch.Tensor]] = None
    output_subbands: Optional[Dict[str, torch.Tensor]] = None


class WaveletNAFNet(BaseDenoiser):
    """
    Wavelet-based NAFNet.

    Default behavior:
        noisy input x
        -> predict residual noise
        -> pred_clean = x - pred_noise
    """

    def __init__(
        self,
        img_channel: int = 1,
        low_width: int = 16,
        low_enc_blk_nums: tuple[int, ...] = (1, 2, 2),
        low_middle_blk_num: int = 4,
        low_dec_blk_nums: tuple[int, ...] = (2, 2, 1),
        high_width: int = 16,
        high_enc_blk_nums: tuple[int, ...] = (2, 3, 3),
        high_middle_blk_num: int = 6,
        high_dec_blk_nums: tuple[int, ...] = (6, 6, 3),
        dropout_rate: float = 0.0,
        predict_mode: str = "noise",
        return_subbands: bool = False,
    ) -> None:
        super().__init__()

        if img_channel != 1:
            raise ValueError("This implementation expects img_channel=1.")

        if predict_mode not in {"noise", "clean"}:
            raise ValueError("predict_mode must be 'noise' or 'clean'.")

        self.img_channel = img_channel
        self.predict_mode = predict_mode
        self.return_subbands = return_subbands

        self.dwt = HaarDWT()
        self.idwt = HaarIDWT()

        self.low_branch = NAFBranch(
            in_channels=img_channel,
            out_channels=img_channel,
            width=low_width,
            enc_blk_nums=low_enc_blk_nums,
            middle_blk_num=low_middle_blk_num,
            dec_blk_nums=low_dec_blk_nums,
            dropout_rate=dropout_rate,
        )

        self.high_branch = NAFBranch(
            in_channels=img_channel * 3,
            out_channels=img_channel * 3,
            width=high_width,
            enc_blk_nums=high_enc_blk_nums,
            middle_blk_num=high_middle_blk_num,
            dec_blk_nums=high_dec_blk_nums,
            dropout_rate=dropout_rate,
        )

        self.post_conv = nn.Conv2d(
            img_channel,
            img_channel,
            kernel_size=3,
            stride=1,
            padding=1,
        )

        self.debug_output: Optional[WaveletDebugOutput] = None

    def _validate_input(self, x: torch.Tensor) -> None:
        if x.ndim != 4:
            raise ValueError(f"Expected input shape [B, C, H, W], got {tuple(x.shape)}")

        if x.shape[1] != self.img_channel:
            raise ValueError(f"Expected {self.img_channel} channel(s), got {x.shape[1]}")

        if x.shape[-2] % 2 != 0 or x.shape[-1] % 2 != 0:
            raise ValueError(
                f"Input height and width must be even for DWT, got {tuple(x.shape[-2:])}"
            )

    def forward(self, x: torch.Tensor) -> DenoiseOutput:
        self._validate_input(x)

        ll, lh, hl, hh = self.dwt(x)

        ll_out = self.low_branch(ll)

        high_in = torch.cat([lh, hl, hh], dim=1)
        high_out = self.high_branch(high_in)

        lh_out, hl_out, hh_out = torch.chunk(high_out, chunks=3, dim=1)

        rec = self.idwt(ll_out, lh_out, hl_out, hh_out)
        direct = self.post_conv(rec)

        if self.predict_mode == "noise":
            pred_noise = direct
            pred_clean = x - pred_noise
        else:
            pred_clean = direct
            pred_noise = x - pred_clean

        if self.return_subbands:
            self.debug_output = WaveletDebugOutput(
                input_subbands={
                    "ll": ll,
                    "lh": lh,
                    "hl": hl,
                    "hh": hh,
                },
                output_subbands={
                    "ll": ll_out,
                    "lh": lh_out,
                    "hl": hl_out,
                    "hh": hh_out,
                },
            )
        else:
            self.debug_output = None

        return DenoiseOutput(
            clean=pred_clean,
            noise=pred_noise,
        )