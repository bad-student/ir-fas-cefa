"""IR-MiniFASNet-CDC: Edge-lightweight single-channel IR face anti-spoofing architecture.

Paper foundations:
1. MiniFASNet V2 SE & SENet (CVPR 2018):
   Depthwise-separable residual backbone with Squeeze-and-Excitation channel attention.
2. Rep-CDC (Central Difference Convolution, CDCN, CVPR 2020):
   Captures illumination-invariant local micro-texture gradients via central differences,
   and algebraically folds into standard nn.Conv2d during deployment for zero extra FLOPs.
3. FTGenerator (ECCV 2018):
   Auxiliary 2D-FFT spectrum reconstruction branch during training to catch screen/print grids.
4. PixBiSHead (DeepPixBiS, CVPR 2019):
   16x16 pixel-wise binary supervision head during training to defeat cutout masks & partial-face attacks.
"""

from __future__ import annotations

import copy
from typing import Dict, List, Optional, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

from ir_fas.config import get_kernel_size

CHANNEL_CONFIG_1_8M: List[int] = [
    32, 32, 103, 103, 64,
    13, 13, 64, 13, 13, 64, 13, 13, 64, 13, 13, 64,
    231, 231, 128,
    231, 231, 128, 52, 52, 128, 26, 26, 128, 77, 77, 128, 26, 26, 128, 26, 26, 128,
    308, 308, 128,
    26, 26, 128, 26, 26, 128,
    512, 512,
]


class Flatten(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x.view(x.size(0), -1)


class SEModule(nn.Module):
    """Squeeze-and-Excitation channel attention (CVPR 2018)."""

    def __init__(self, channels: int, reduction: int = 4) -> None:
        super().__init__()
        mid = max(4, channels // reduction)
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.fc1 = nn.Conv2d(channels, mid, kernel_size=1, padding=0, bias=False)
        self.bn1 = nn.BatchNorm2d(mid)
        self.relu = nn.ReLU(inplace=True)
        self.fc2 = nn.Conv2d(mid, channels, kernel_size=1, padding=0, bias=False)
        self.bn2 = nn.BatchNorm2d(channels)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        scale = self.avg_pool(x)
        scale = self.relu(self.bn1(self.fc1(scale)))
        scale = self.sigmoid(self.bn2(self.fc2(scale)))
        return x * scale


class RepCDC2d(nn.Module):
    """Re-parameterizable Central Difference Convolution (CVPR 2020 CDCN).

    Training equivalence:
        y(p0) = theta * sum_{pn in R} w(pn)*(x(p0+pn) - x(p0))
              + (1 - theta) * sum_{pn in R} w(pn)*x(p0+pn)
              = sum_{pn in R} w(pn)*x(p0+pn) - theta * sum(w) * x(p0)

    Calling `reparameterize()` folds the central-difference term into `self.conv.weight`
    so inference runs as a pure `nn.Conv2d` with zero extra FLOPs and full INT8 support.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: Union[int, Tuple[int, int]] = 3,
        stride: Union[int, Tuple[int, int]] = 1,
        padding: Union[int, Tuple[int, int]] = 1,
        dilation: Union[int, Tuple[int, int]] = 1,
        groups: int = 1,
        bias: bool = False,
        theta: float = 0.7,
        learnable_theta: bool = False,
    ) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = (
            (kernel_size, kernel_size)
            if isinstance(kernel_size, int)
            else tuple(kernel_size)
        )
        self.stride = (stride, stride) if isinstance(stride, int) else tuple(stride)
        self.padding = (
            (padding, padding) if isinstance(padding, int) else tuple(padding)
        )
        self.dilation = (
            (dilation, dilation) if isinstance(dilation, int) else tuple(dilation)
        )
        self.groups = groups
        self.deployed = False

        self.conv = nn.Conv2d(
            in_channels=in_channels,
            out_channels=out_channels,
            kernel_size=self.kernel_size,
            stride=self.stride,
            padding=self.padding,
            dilation=self.dilation,
            groups=groups,
            bias=bias,
        )

        self.learnable_theta = learnable_theta
        if learnable_theta:
            clamped = min(max(theta, 1e-4), 1.0 - 1e-4)
            init_logit = torch.log(torch.tensor(clamped / (1.0 - clamped)))
            self.theta_logit = nn.Parameter(init_logit)
        else:
            self.register_buffer("theta_const", torch.tensor(float(theta)))

    def get_theta(self) -> torch.Tensor:
        if self.learnable_theta:
            return torch.sigmoid(self.theta_logit)
        return self.theta_const

    def get_effective_weight(self) -> torch.Tensor:
        weight = self.conv.weight
        kh, kw = self.kernel_size
        if kh == 1 and kw == 1:
            return weight
        theta = self.get_theta().to(dtype=weight.dtype, device=weight.device)
        cy, cx = kh // 2, kw // 2
        kernel_sum = weight.sum(dim=(2, 3))
        weight_diff = torch.zeros_like(weight)
        weight_diff[:, :, cy, cx] = theta * kernel_sum
        return weight - weight_diff

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.deployed:
            return self.conv(x)
        w_eff = self.get_effective_weight()
        return F.conv2d(
            x,
            w_eff,
            self.conv.bias,
            stride=self.stride,
            padding=self.padding,
            dilation=self.dilation,
            groups=self.groups,
        )

    @torch.no_grad()
    def reparameterize(self) -> nn.Conv2d:
        """Fold CDC differential term into standard nn.Conv2d weights in-place."""
        if not self.deployed:
            w_eff = self.get_effective_weight().detach().clone()
            self.conv.weight.copy_(w_eff)
            self.deployed = True
        return self.conv


class ConvBlockCDC(nn.Module):
    """Conv (optionally RepCDC2d) + BatchNorm2d + PReLU."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel: Tuple[int, int] = (1, 1),
        stride: Tuple[int, int] = (1, 1),
        padding: Tuple[int, int] = (0, 0),
        groups: int = 1,
        use_cdc: bool = False,
        theta: float = 0.7,
    ) -> None:
        super().__init__()
        if use_cdc and (kernel[0] > 1 or kernel[1] > 1):
            self.conv: nn.Module = RepCDC2d(
                in_channels,
                out_channels,
                kernel_size=kernel,
                stride=stride,
                padding=padding,
                groups=groups,
                bias=False,
                theta=theta,
            )
        else:
            self.conv = nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size=kernel,
                stride=stride,
                padding=padding,
                groups=groups,
                bias=False,
            )
        self.bn = nn.BatchNorm2d(out_channels)
        self.prelu = nn.PReLU(out_channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.prelu(self.bn(self.conv(x)))


class LinearBlock(nn.Module):
    """Linear Conv + BatchNorm2d without non-linear activation."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel: Tuple[int, int] = (1, 1),
        stride: Tuple[int, int] = (1, 1),
        padding: Tuple[int, int] = (0, 0),
        groups: int = 1,
    ) -> None:
        super().__init__()
        self.conv = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size=kernel,
            stride=stride,
            padding=padding,
            groups=groups,
            bias=False,
        )
        self.bn = nn.BatchNorm2d(out_channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.bn(self.conv(x))


class DepthWiseCDC(nn.Module):
    """Inverted residual depthwise block with optional RepCDC2d & SE attention."""

    def __init__(
        self,
        c1: Tuple[int, int],
        c2: Tuple[int, int],
        c3: Tuple[int, int],
        residual: bool = False,
        kernel: Tuple[int, int] = (3, 3),
        stride: Tuple[int, int] = (2, 2),
        padding: Tuple[int, int] = (1, 1),
        use_cdc: bool = True,
        theta: float = 0.7,
        use_se: bool = False,
        se_reduction: int = 8,
    ) -> None:
        super().__init__()
        c1_in, c1_out = c1
        c2_in, c2_out = c2
        c3_in, c3_out = c3

        self.conv = ConvBlockCDC(
            c1_in, c1_out, kernel=(1, 1), padding=(0, 0), stride=(1, 1), use_cdc=False
        )
        self.conv_dw = ConvBlockCDC(
            c2_in,
            c2_out,
            groups=c2_in,
            kernel=kernel,
            padding=padding,
            stride=stride,
            use_cdc=use_cdc,
            theta=theta,
        )
        self.project = LinearBlock(
            c3_in, c3_out, kernel=(1, 1), padding=(0, 0), stride=(1, 1)
        )
        self.residual = residual
        self.use_se = use_se and residual
        if self.use_se:
            self.se_module = SEModule(c3_out, se_reduction)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        short_cut = x if self.residual else None
        x = self.conv(x)
        x = self.conv_dw(x)
        x = self.project(x)
        if self.residual:
            if self.use_se:
                x = self.se_module(x)
            assert short_cut is not None
            return short_cut + x
        return x


class ResidualSECDC(nn.Module):
    """Stack of DepthWiseCDC blocks with SE attention on the final block."""

    def __init__(
        self,
        c1: List[Tuple[int, int]],
        c2: List[Tuple[int, int]],
        c3: List[Tuple[int, int]],
        num_block: int,
        kernel: Tuple[int, int] = (3, 3),
        stride: Tuple[int, int] = (1, 1),
        padding: Tuple[int, int] = (1, 1),
        use_cdc: bool = True,
        theta: float = 0.7,
        se_reduction: int = 4,
    ) -> None:
        super().__init__()
        modules = []
        for i in range(num_block):
            modules.append(
                DepthWiseCDC(
                    c1[i],
                    c2[i],
                    c3[i],
                    residual=True,
                    kernel=kernel,
                    stride=stride,
                    padding=padding,
                    use_cdc=use_cdc,
                    theta=theta,
                    use_se=(i == num_block - 1),
                    se_reduction=se_reduction,
                )
            )
        self.model = nn.Sequential(*modules)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x)


class FTGenerator(nn.Module):
    """Auxiliary Fourier Transform head (ECCV 2018) for training-time supervision."""

    def __init__(self, in_channels: int = 128, out_channels: int = 1) -> None:
        super().__init__()
        self.fourier_transform = nn.Sequential(
            nn.Conv2d(in_channels, 128, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, out_channels, kernel_size=3, padding=1, bias=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.fourier_transform(x))


class PixBiSHead(nn.Module):
    """Deep Pixel-wise Binary Supervision head (CVPR 2019 DeepPixBiS).

    Outputs a spatial logit map (16x16 for 128x128 input) where 1.0 = bona fide skin
    and 0.0 = spoof patch, defeating cutout masks and half-face attacks.
    """

    def __init__(self, in_channels: int = 128) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, 64, kernel_size=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Dropout2d(p=0.2),
            nn.Conv2d(64, 1, kernel_size=1, bias=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class IRMiniFASNetCDC(nn.Module):
    """Single-modal IR MiniFASNetV2SE upgraded with Rep-CDC + FT + PixBiS.

    Label convention:
        - logit[0]: Real (Bona Fide)
        - logit[1]: Spoof (Presentation Attack)
    """

    def __init__(
        self,
        num_channels: int = 1,
        num_classes: int = 2,
        embedding_size: int = 128,
        conv6_kernel: Tuple[int, int] = (8, 8),
        dropout_prob: float = 0.75,
        cdc_theta: float = 0.7,
        width_mult: float = 1.0,
        include_aux_heads: bool = True,
        include_ft_head: bool = True,
        include_pix_head: bool = True,
        pix_fusion_alpha: float = 0.0,
    ) -> None:
        super().__init__()
        if not (0.0 <= pix_fusion_alpha <= 1.0):
            raise ValueError(
                f"pix_fusion_alpha must be in [0.0, 1.0], got {pix_fusion_alpha}"
            )
        self.num_channels = num_channels
        self.num_classes = num_classes
        self.embedding_size = embedding_size
        self.cdc_theta = cdc_theta
        self.include_aux_heads = include_aux_heads
        self.include_ft_head = include_ft_head
        self.include_pix_head = include_pix_head
        self.pix_fusion_alpha = float(pix_fusion_alpha)

        if width_mult != 1.0:
            cfg = [max(8, int(round(c * width_mult))) for c in CHANNEL_CONFIG_1_8M]
        else:
            cfg = list(CHANNEL_CONFIG_1_8M)

        self.conv1 = ConvBlockCDC(
            num_channels,
            cfg[0],
            kernel=(3, 3),
            stride=(2, 2),
            padding=(1, 1),
            use_cdc=True,
            theta=cdc_theta,
        )
        self.conv2_dw = ConvBlockCDC(
            cfg[0],
            cfg[1],
            kernel=(3, 3),
            stride=(1, 1),
            padding=(1, 1),
            groups=cfg[1],
            use_cdc=True,
            theta=cdc_theta,
        )

        # Stage 1 -> 32x32
        self.conv_23 = DepthWiseCDC(
            (cfg[1], cfg[2]),
            (cfg[2], cfg[3]),
            (cfg[3], cfg[4]),
            residual=False,
            kernel=(3, 3),
            stride=(2, 2),
            padding=(1, 1),
            use_cdc=True,
            theta=cdc_theta,
        )
        self.conv_3 = ResidualSECDC(
            [(cfg[4], cfg[5]), (cfg[7], cfg[8]), (cfg[10], cfg[11]), (cfg[13], cfg[14])],
            [(cfg[5], cfg[6]), (cfg[8], cfg[9]), (cfg[11], cfg[12]), (cfg[14], cfg[15])],
            [(cfg[6], cfg[7]), (cfg[9], cfg[10]), (cfg[12], cfg[13]), (cfg[15], cfg[16])],
            num_block=4,
            use_cdc=True,
            theta=cdc_theta,
        )

        # Stage 2 -> 16x16
        self.conv_34 = DepthWiseCDC(
            (cfg[16], cfg[17]),
            (cfg[17], cfg[18]),
            (cfg[18], cfg[19]),
            residual=False,
            kernel=(3, 3),
            stride=(2, 2),
            padding=(1, 1),
            use_cdc=True,
            theta=cdc_theta,
        )
        self.conv_4 = ResidualSECDC(
            [
                (cfg[19], cfg[20]),
                (cfg[22], cfg[23]),
                (cfg[25], cfg[26]),
                (cfg[28], cfg[29]),
                (cfg[31], cfg[32]),
                (cfg[34], cfg[35]),
            ],
            [
                (cfg[20], cfg[21]),
                (cfg[23], cfg[24]),
                (cfg[26], cfg[27]),
                (cfg[29], cfg[30]),
                (cfg[32], cfg[33]),
                (cfg[35], cfg[36]),
            ],
            [
                (cfg[21], cfg[22]),
                (cfg[24], cfg[25]),
                (cfg[27], cfg[28]),
                (cfg[30], cfg[31]),
                (cfg[33], cfg[34]),
                (cfg[36], cfg[37]),
            ],
            num_block=6,
            use_cdc=True,
            theta=cdc_theta,
        )

        # Stage 3 -> 8x8
        self.conv_45 = DepthWiseCDC(
            (cfg[37], cfg[38]),
            (cfg[38], cfg[39]),
            (cfg[39], cfg[40]),
            residual=False,
            kernel=(3, 3),
            stride=(2, 2),
            padding=(1, 1),
            use_cdc=False,
        )
        self.conv_5 = ResidualSECDC(
            [(cfg[40], cfg[41]), (cfg[43], cfg[44])],
            [(cfg[41], cfg[42]), (cfg[44], cfg[45])],
            [(cfg[42], cfg[43]), (cfg[45], cfg[46])],
            num_block=2,
            use_cdc=False,
        )

        self.conv_6_sep = ConvBlockCDC(
            cfg[46], cfg[47], kernel=(1, 1), stride=(1, 1), padding=(0, 0), use_cdc=False
        )
        self.conv_6_dw = LinearBlock(
            cfg[47],
            cfg[48],
            groups=cfg[48],
            kernel=conv6_kernel,
            stride=(1, 1),
            padding=(0, 0),
        )
        self.conv_6_flatten = Flatten()
        self.linear = nn.Linear(cfg[48], embedding_size, bias=False)
        self.bn = nn.BatchNorm1d(embedding_size)
        self.dropout = nn.Dropout(p=dropout_prob)
        self.logits = nn.Linear(embedding_size, num_classes, bias=False)

        stage2_channels = cfg[37]
        if include_aux_heads:
            self.ft_generator: Optional[FTGenerator] = (
                FTGenerator(in_channels=stage2_channels, out_channels=1)
                if include_ft_head
                else None
            )
            self.pix_head: Optional[PixBiSHead] = (
                PixBiSHead(in_channels=stage2_channels)
                if include_pix_head
                else None
            )
        else:
            self.ft_generator = None
            self.pix_head = None

        self._initialize_weights()

    def _initialize_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                if m.out_channels == 1:
                    nn.init.normal_(m.weight, std=0.01)
                else:
                    nn.init.kaiming_normal_(
                        m.weight, mode="fan_out", nonlinearity="relu"
                    )
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, (nn.BatchNorm2d, nn.BatchNorm1d, nn.GroupNorm)):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, std=0.001)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)

    def forward(
        self, x: torch.Tensor, return_aux: bool = False
    ) -> Union[
        torch.Tensor, Tuple[torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]]
    ]:
        x = self.conv1(x)
        x = self.conv2_dw(x)
        x = self.conv_23(x)
        x = self.conv_3(x)
        x = self.conv_34(x)
        feat_stage2 = self.conv_4(x)

        out = self.conv_45(feat_stage2)
        out = self.conv_5(out)
        out = self.conv_6_sep(out)
        out = self.conv_6_dw(out)
        out = self.conv_6_flatten(out)
        out = self.linear(out)
        out = self.bn(out)
        out = self.dropout(out)
        cls_logits = self.logits(out)

        if (
            self.include_aux_heads
            and (self.training or return_aux)
            and (self.ft_generator is not None or self.pix_head is not None)
        ):
            ft_pred = (
                self.ft_generator(feat_stage2)
                if self.ft_generator is not None
                else None
            )
            pix_logits = (
                self.pix_head(feat_stage2) if self.pix_head is not None else None
            )
            return cls_logits, ft_pred, pix_logits

        if not torch.jit.is_tracing() and return_aux:
            return cls_logits, None, None

        if self.pix_fusion_alpha > 0.0 and self.pix_head is not None:
            pix_map = self.pix_head(feat_stage2)
            pix_mean = pix_map.mean(dim=(2, 3))
            pix_2cls = torch.cat([0.5 * pix_mean, -0.5 * pix_mean], dim=1)
            return (1.0 - self.pix_fusion_alpha) * cls_logits + (
                self.pix_fusion_alpha * pix_2cls
            )

        return cls_logits

    def reparameterize_for_deploy(
        self,
        temperature: float = 1.0,
        pix_fusion_alpha: Optional[float] = None,
    ) -> "IRMiniFASNetCDC":
        """Fold RepCDC2d layers into Conv2d, fold optional temperature, and prune unused aux heads.

        When `pix_fusion_alpha > 0`, keeps `pix_head` for 16x16 spatial fusion at inference
        (only ~8k params / ~2M MACs) while pruning `ft_generator`.
        """
        if temperature <= 0.0:
            raise ValueError(f"temperature must be > 0, got {temperature}")
        if pix_fusion_alpha is not None:
            if not (0.0 <= pix_fusion_alpha <= 1.0):
                raise ValueError(
                    f"pix_fusion_alpha must be in [0.0, 1.0], got {pix_fusion_alpha}"
                )
            self.pix_fusion_alpha = float(pix_fusion_alpha)
        self.eval()
        for module in self.modules():
            if isinstance(module, RepCDC2d):
                module.reparameterize()

        keep_pix = self.pix_fusion_alpha > 0.0 and self.pix_head is not None
        if temperature != 1.0:
            with torch.no_grad():
                self.logits.weight.div_(float(temperature))
                if self.logits.bias is not None:
                    self.logits.bias.div_(float(temperature))
                if keep_pix and self.pix_head is not None:
                    # Fold temperature into the final 1x1 conv of PixBiSHead so fused logits scale identically.
                    last_conv = self.pix_head.net[-1]
                    if isinstance(last_conv, nn.Conv2d):
                        last_conv.weight.div_(float(temperature))
                        if last_conv.bias is not None:
                            last_conv.bias.div_(float(temperature))

        self.ft_generator = None
        if not keep_pix:
            self.pix_head = None
        self.include_aux_heads = False
        return self

    def get_deploy_model(
        self,
        temperature: float = 1.0,
        pix_fusion_alpha: Optional[float] = None,
    ) -> "IRMiniFASNetCDC":
        """Return a deep-copied, reparameterized model for edge ONNX export."""
        deploy_model = copy.deepcopy(self).cpu()
        deploy_model.reparameterize_for_deploy(
            temperature=temperature, pix_fusion_alpha=pix_fusion_alpha
        )
        return deploy_model


def _make_divisible(v: float, divisor: int = 16, min_value: Optional[int] = None) -> int:
    if min_value is None:
        min_value = divisor
    new_v = max(min_value, int(v + divisor / 2) // divisor * divisor)
    if new_v < 0.9 * v:
        new_v += divisor
    return int(new_v)


class InvertedResidualReLU6(nn.Module):
    """INT8-friendly inverted residual block with bounded ReLU6 & optional SE."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        stride: int = 1,
        expand_ratio: float = 3.0,
        use_se: bool = False,
        se_reduction: int = 4,
        use_cdc: bool = False,
        cdc_theta: float = 0.0,
    ) -> None:
        super().__init__()
        mid_channels = _make_divisible(in_channels * expand_ratio, divisor=16)
        self.use_residual = stride == 1 and in_channels == out_channels

        layers: List[nn.Module] = []
        if mid_channels != in_channels:
            layers.extend(
                [
                    nn.Conv2d(in_channels, mid_channels, kernel_size=1, bias=False),
                    nn.BatchNorm2d(mid_channels),
                    nn.ReLU6(inplace=True),
                ]
            )

        if use_cdc and cdc_theta > 0.0:
            dw_conv: nn.Module = RepCDC2d(
                mid_channels,
                mid_channels,
                kernel_size=3,
                stride=stride,
                padding=1,
                groups=mid_channels,
                bias=False,
                theta=cdc_theta,
            )
        else:
            dw_conv = nn.Conv2d(
                mid_channels,
                mid_channels,
                kernel_size=3,
                stride=stride,
                padding=1,
                groups=mid_channels,
                bias=False,
            )
        layers.extend(
            [
                dw_conv,
                nn.BatchNorm2d(mid_channels),
                nn.ReLU6(inplace=True),
                nn.Conv2d(mid_channels, out_channels, kernel_size=1, bias=False),
                nn.BatchNorm2d(out_channels),
            ]
        )
        self.block = nn.Sequential(*layers)
        self.se: Optional[SEModule] = (
            SEModule(out_channels, reduction=se_reduction) if use_se else None
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.block(x)
        if self.se is not None:
            out = self.se(out)
        if self.use_residual:
            return x + out
        return out


class IRFASNetV2(nn.Module):
    """Stage-B INT8-friendly multi-scale IR anti-spoofing backbone (ReLU6, regular channels).

    Key upgrades over IRMiniFASNetCDC (Stage A):
      1. Zero PReLU: bounded ReLU6 activations throughout for near-lossless static INT8 PTQ.
      2. Regular 16-aligned channels (no narrow 13/26 bottlenecks) for SIMD/NPU efficiency.
      3. Multi-scale fusion across Stage 1 (32x32), Stage 2 (16x16), and Stage 3 (8x8)
         with position-invariant AdaptiveAvgPool2d(1) to eliminate fixed-grid shortcuts.
      4. Same deploy/reparameterization/aux-head API as IRMiniFASNetCDC.
    """

    def __init__(
        self,
        num_channels: int = 1,
        num_classes: int = 2,
        embedding_size: int = 256,
        dropout_prob: float = 0.25,
        cdc_theta: float = 0.0,
        width_mult: float = 1.0,
        include_aux_heads: bool = True,
        include_ft_head: bool = False,
        include_pix_head: bool = True,
        pix_fusion_alpha: float = 0.0,
    ) -> None:
        super().__init__()
        if not (0.0 <= pix_fusion_alpha <= 1.0):
            raise ValueError(
                f"pix_fusion_alpha must be in [0.0, 1.0], got {pix_fusion_alpha}"
            )
        self.num_channels = num_channels
        self.num_classes = num_classes
        self.embedding_size = embedding_size
        self.cdc_theta = float(cdc_theta)
        self.include_aux_heads = include_aux_heads
        self.include_ft_head = include_ft_head
        self.include_pix_head = include_pix_head
        self.pix_fusion_alpha = float(pix_fusion_alpha)

        c_stem = _make_divisible(32 * width_mult, divisor=16)
        c_s1 = _make_divisible(48 * width_mult, divisor=16)
        c_s2 = _make_divisible(96 * width_mult, divisor=16)
        c_s3 = _make_divisible(160 * width_mult, divisor=16)
        c_s4 = _make_divisible(256 * width_mult, divisor=16)
        c_p1 = _make_divisible(64 * width_mult, divisor=16)
        c_p2 = _make_divisible(96 * width_mult, divisor=16)

        use_cdc_early = self.cdc_theta > 0.0
        stem_conv: nn.Module = (
            RepCDC2d(
                num_channels,
                c_stem,
                kernel_size=3,
                stride=2,
                padding=1,
                bias=False,
                theta=self.cdc_theta,
            )
            if use_cdc_early
            else nn.Conv2d(
                num_channels, c_stem, kernel_size=3, stride=2, padding=1, bias=False
            )
        )
        # 128 -> 64
        self.stem = nn.Sequential(
            stem_conv,
            nn.BatchNorm2d(c_stem),
            nn.ReLU6(inplace=True),
            InvertedResidualReLU6(
                c_stem,
                c_stem,
                stride=1,
                expand_ratio=1.0,
                use_se=False,
                use_cdc=use_cdc_early,
                cdc_theta=self.cdc_theta,
            ),
        )

        # Stage 1: 64 -> 32
        self.stage1 = nn.Sequential(
            InvertedResidualReLU6(
                c_stem, c_s1, stride=2, expand_ratio=3.0, use_se=False,
                use_cdc=use_cdc_early, cdc_theta=self.cdc_theta,
            ),
            InvertedResidualReLU6(
                c_s1, c_s1, stride=1, expand_ratio=3.0, use_se=False,
                use_cdc=use_cdc_early, cdc_theta=self.cdc_theta,
            ),
            InvertedResidualReLU6(
                c_s1, c_s1, stride=1, expand_ratio=3.0, use_se=True,
                use_cdc=use_cdc_early, cdc_theta=self.cdc_theta,
            ),
        )

        # Stage 2: 32 -> 16
        self.stage2 = nn.Sequential(
            InvertedResidualReLU6(
                c_s1, c_s2, stride=2, expand_ratio=4.0, use_se=False,
                use_cdc=use_cdc_early, cdc_theta=self.cdc_theta,
            ),
            InvertedResidualReLU6(
                c_s2, c_s2, stride=1, expand_ratio=3.0, use_se=False,
            ),
            InvertedResidualReLU6(
                c_s2, c_s2, stride=1, expand_ratio=3.0, use_se=True,
            ),
            InvertedResidualReLU6(
                c_s2, c_s2, stride=1, expand_ratio=3.0, use_se=True,
            ),
        )

        # Stage 3: 16 -> 8
        self.stage3 = nn.Sequential(
            InvertedResidualReLU6(
                c_s2, c_s3, stride=2, expand_ratio=4.0, use_se=False,
            ),
            InvertedResidualReLU6(
                c_s3, c_s3, stride=1, expand_ratio=3.0, use_se=False,
            ),
            InvertedResidualReLU6(
                c_s3, c_s3, stride=1, expand_ratio=3.0, use_se=True,
            ),
            InvertedResidualReLU6(
                c_s3, c_s3, stride=1, expand_ratio=3.0, use_se=True,
            ),
        )

        # Stage 4 projection: 8x8
        self.stage4 = nn.Sequential(
            nn.Conv2d(c_s3, c_s4, kernel_size=1, bias=False),
            nn.BatchNorm2d(c_s4),
            nn.ReLU6(inplace=True),
        )

        # Multi-scale global pooling projections
        self.ms_proj1 = nn.Sequential(
            nn.Conv2d(c_s1, c_p1, kernel_size=1, bias=False),
            nn.BatchNorm2d(c_p1),
            nn.ReLU6(inplace=True),
        )
        self.ms_proj2 = nn.Sequential(
            nn.Conv2d(c_s2, c_p2, kernel_size=1, bias=False),
            nn.BatchNorm2d(c_p2),
            nn.ReLU6(inplace=True),
        )
        self.gap = nn.AdaptiveAvgPool2d(1)
        self.flatten = Flatten()

        fused_dim = c_p1 + c_p2 + c_s4
        self.linear = nn.Linear(fused_dim, embedding_size, bias=False)
        self.bn = nn.BatchNorm1d(embedding_size)
        self.head_act = nn.ReLU6(inplace=True)
        self.dropout = nn.Dropout(p=dropout_prob)
        self.logits = nn.Linear(embedding_size, num_classes, bias=True)

        if include_aux_heads:
            self.ft_generator: Optional[FTGenerator] = (
                FTGenerator(in_channels=c_s2, out_channels=1)
                if include_ft_head
                else None
            )
            self.pix_head: Optional[PixBiSHead] = (
                PixBiSHead(in_channels=c_s2) if include_pix_head else None
            )
        else:
            self.ft_generator = None
            self.pix_head = None

        self._initialize_weights()

    def _initialize_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                if m.out_channels == 1:
                    nn.init.normal_(m.weight, std=0.01)
                else:
                    nn.init.kaiming_normal_(
                        m.weight, mode="fan_out", nonlinearity="relu"
                    )
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, (nn.BatchNorm2d, nn.BatchNorm1d, nn.GroupNorm)):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, std=0.01)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)

    def forward(
        self, x: torch.Tensor, return_aux: bool = False
    ) -> Union[
        torch.Tensor, Tuple[torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]]
    ]:
        x = self.stem(x)
        feat_s1 = self.stage1(x)
        feat_s2 = self.stage2(feat_s1)
        feat_s3 = self.stage3(feat_s2)
        feat_s4 = self.stage4(feat_s3)

        g1 = self.flatten(self.gap(self.ms_proj1(feat_s1)))
        g2 = self.flatten(self.gap(self.ms_proj2(feat_s2)))
        g4 = self.flatten(self.gap(feat_s4))
        fused = torch.cat([g1, g2, g4], dim=1)

        emb = self.head_act(self.bn(self.linear(fused)))
        cls_logits = self.logits(self.dropout(emb))

        if (
            self.include_aux_heads
            and (self.training or return_aux)
            and (self.ft_generator is not None or self.pix_head is not None)
        ):
            ft_pred = (
                self.ft_generator(feat_s2)
                if self.ft_generator is not None
                else None
            )
            pix_logits = (
                self.pix_head(feat_s2) if self.pix_head is not None else None
            )
            return cls_logits, ft_pred, pix_logits

        if not torch.jit.is_tracing() and return_aux:
            return cls_logits, None, None

        if self.pix_fusion_alpha > 0.0 and self.pix_head is not None:
            pix_map = self.pix_head(feat_s2)
            pix_mean = pix_map.mean(dim=(2, 3))
            pix_2cls = torch.cat([0.5 * pix_mean, -0.5 * pix_mean], dim=1)
            return (1.0 - self.pix_fusion_alpha) * cls_logits + (
                self.pix_fusion_alpha * pix_2cls
            )

        return cls_logits

    def reparameterize_for_deploy(
        self,
        temperature: float = 1.0,
        pix_fusion_alpha: Optional[float] = None,
    ) -> "IRFASNetV2":
        if temperature <= 0.0:
            raise ValueError(f"temperature must be > 0, got {temperature}")
        if pix_fusion_alpha is not None:
            if not (0.0 <= pix_fusion_alpha <= 1.0):
                raise ValueError(
                    f"pix_fusion_alpha must be in [0.0, 1.0], got {pix_fusion_alpha}"
                )
            self.pix_fusion_alpha = float(pix_fusion_alpha)
        self.eval()
        for module in self.modules():
            if isinstance(module, RepCDC2d):
                module.reparameterize()

        keep_pix = self.pix_fusion_alpha > 0.0 and self.pix_head is not None
        if temperature != 1.0:
            with torch.no_grad():
                self.logits.weight.div_(float(temperature))
                if self.logits.bias is not None:
                    self.logits.bias.div_(float(temperature))
                if keep_pix and self.pix_head is not None:
                    last_conv = self.pix_head.net[-1]
                    if isinstance(last_conv, nn.Conv2d):
                        last_conv.weight.div_(float(temperature))
                        if last_conv.bias is not None:
                            last_conv.bias.div_(float(temperature))

        self.ft_generator = None
        if not keep_pix:
            self.pix_head = None
        self.include_aux_heads = False
        return self

    def get_deploy_model(
        self,
        temperature: float = 1.0,
        pix_fusion_alpha: Optional[float] = None,
    ) -> "IRFASNetV2":
        deploy_model = copy.deepcopy(self).cpu()
        deploy_model.reparameterize_for_deploy(
            temperature=temperature, pix_fusion_alpha=pix_fusion_alpha
        )
        return deploy_model


def build_ir_minifas_cdc(
    input_size: int = 128,
    num_channels: int = 1,
    num_classes: int = 2,
    embedding_size: int = 128,
    dropout_prob: float = 0.75,
    cdc_theta: float = 0.7,
    width_mult: float = 1.0,
    include_aux_heads: bool = True,
    include_ft_head: bool = True,
    include_pix_head: bool = True,
    pix_fusion_alpha: float = 0.0,
) -> IRMiniFASNetCDC:
    """Factory function for IR-MiniFASNet-CDC (Stage A)."""
    conv6_kernel = get_kernel_size(input_size, input_size)
    return IRMiniFASNetCDC(
        num_channels=num_channels,
        num_classes=num_classes,
        embedding_size=embedding_size,
        conv6_kernel=conv6_kernel,
        dropout_prob=dropout_prob,
        cdc_theta=cdc_theta,
        width_mult=width_mult,
        include_aux_heads=include_aux_heads,
        include_ft_head=include_ft_head,
        include_pix_head=include_pix_head,
        pix_fusion_alpha=pix_fusion_alpha,
    )


def build_ir_fas_model(
    arch: str = "ir_minifas_cdc",
    input_size: int = 128,
    num_channels: int = 1,
    num_classes: int = 2,
    embedding_size: int = 128,
    dropout_prob: float = 0.75,
    cdc_theta: float = 0.7,
    width_mult: float = 1.0,
    include_aux_heads: bool = True,
    include_ft_head: bool = True,
    include_pix_head: bool = True,
    pix_fusion_alpha: float = 0.0,
) -> Union[IRMiniFASNetCDC, IRFASNetV2]:
    """Unified factory supporting Stage-A (`ir_minifas_cdc`) and Stage-B (`ir_fas_v2`)."""
    arch_norm = arch.strip().lower()
    if arch_norm == "ir_minifas_cdc":
        return build_ir_minifas_cdc(
            input_size=input_size,
            num_channels=num_channels,
            num_classes=num_classes,
            embedding_size=embedding_size,
            dropout_prob=dropout_prob,
            cdc_theta=cdc_theta,
            width_mult=width_mult,
            include_aux_heads=include_aux_heads,
            include_ft_head=include_ft_head,
            include_pix_head=include_pix_head,
            pix_fusion_alpha=pix_fusion_alpha,
        )
    if arch_norm == "ir_fas_v2":
        return IRFASNetV2(
            num_channels=num_channels,
            num_classes=num_classes,
            embedding_size=embedding_size,
            dropout_prob=dropout_prob,
            cdc_theta=cdc_theta,
            width_mult=width_mult,
            include_aux_heads=include_aux_heads,
            include_ft_head=include_ft_head,
            include_pix_head=include_pix_head,
            pix_fusion_alpha=pix_fusion_alpha,
        )
    raise ValueError(
        f"Unsupported arch={arch!r}, expected 'ir_minifas_cdc' or 'ir_fas_v2'"
    )


def summarize_edge_budget(model: nn.Module, input_size: int = 128) -> Dict[str, float]:
    """Count parameters and approximate Conv2d/Linear MACs without external deps."""
    total_params = sum(p.numel() for p in model.parameters())
    macs = 0

    def hook_fn(mod: nn.Module, inp, out):
        nonlocal macs
        if isinstance(mod, nn.Conv2d) and isinstance(out, torch.Tensor):
            _, cout, hout, wout = out.shape
            kh, kw = mod.kernel_size
            cin_per_group = mod.in_channels // mod.groups
            macs += cout * hout * wout * cin_per_group * kh * kw
        elif (
            isinstance(mod, RepCDC2d)
            and not mod.deployed
            and isinstance(out, torch.Tensor)
        ):
            _, cout, hout, wout = out.shape
            kh, kw = mod.kernel_size
            cin_per_group = mod.in_channels // mod.groups
            macs += cout * hout * wout * cin_per_group * kh * kw
        elif isinstance(mod, nn.Linear) and isinstance(out, torch.Tensor):
            macs += mod.in_features * mod.out_features

    handles = [m.register_forward_hook(hook_fn) for m in model.modules()]
    was_training = model.training
    model.eval()
    with torch.no_grad():
        dummy = torch.zeros(1, getattr(model, "num_channels", 1), input_size, input_size)
        model(dummy)
    for h in handles:
        h.remove()
    if was_training:
        model.train()

    return {
        "params": float(total_params),
        "params_M": total_params / 1e6,
        "macs": float(macs),
        "macs_M": macs / 1e6,
    }
