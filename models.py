import torch
import torch.nn as nn
import torch.nn.functional as F


class SEChannelAttention(nn.Module):
    """Squeeze-and-Excitation channel attention to amplify sharp edges and suppress noise."""
    def __init__(self, channels: int, reduction: int = 8):
        super().__init__()
        mid = max(channels // reduction, 8)
        self.fc = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, mid, kernel_size=1),
            nn.SiLU(inplace=True),
            nn.Conv2d(mid, channels, kernel_size=1),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.fc(x)


class ResidualConvBlock(nn.Module):
    """Residual block with SiLU activations and Squeeze-and-Excitation channel attention."""
    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False)
        self.act1 = nn.SiLU(inplace=True)
        self.conv2 = nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False)
        self.se = SEChannelAttention(out_ch)
        self.act2 = nn.SiLU(inplace=True)
        self.shortcut = nn.Conv2d(in_ch, out_ch, kernel_size=1, bias=False) if in_ch != out_ch else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = self.shortcut(x)
        out = self.act1(self.conv1(x))
        out = self.se(self.conv2(out))
        return self.act2(out + residual)


class RedRestorerUNet(nn.Module):
    """
    Stage 1 Network (Red 4x Denoising + Deconvolution + SR NN):
    1. Pooling-free Residual Channel-Attention Trunk at full 80x80 LR resolution
    2. Explicit LR Denoising & Deblurring Head cleans noise BEFORE 4x magnification
    3. Progressive 2x -> 2x PixelShuffle head synthesizes sharp HR details (~1.8 GB VRAM)
    """
    def __init__(self, in_channels: int = 3, base_channels: int = 64, scale_factor: int = 4, num_blocks: int = 8):
        super().__init__()
        assert scale_factor in (2, 4), "scale_factor must be 2 or 4"
        self.scale_factor = scale_factor

        self.head = nn.Conv2d(in_channels, base_channels, kernel_size=3, padding=1)
        self.body = nn.Sequential(*[ResidualConvBlock(base_channels, base_channels) for _ in range(num_blocks)])
        self.body_tail = nn.Conv2d(base_channels, base_channels, kernel_size=3, padding=1)

        # Explicit LR Denoiser & Deblurrer (cleans LR image before 4x bicubic skip)
        self.lr_denoise_conv = nn.Conv2d(base_channels, in_channels, kernel_size=3, padding=1)

        # Progressive Sub-Pixel Upsampling Head (2x -> 2x = 4x)
        if scale_factor == 4:
            self.upsample_head = nn.Sequential(
                nn.Conv2d(base_channels, base_channels * 4, kernel_size=3, padding=1),
                nn.PixelShuffle(2),
                nn.SiLU(inplace=True),
                nn.Conv2d(base_channels, in_channels * 4, kernel_size=3, padding=1),
                nn.PixelShuffle(2),
            )
        else:
            self.upsample_head = nn.Sequential(
                nn.Conv2d(base_channels, in_channels * 4, kernel_size=3, padding=1),
                nn.PixelShuffle(2),
            )

        # Zero-initialize residual output layers for stable, fast convergence
        nn.init.zeros_(self.lr_denoise_conv.weight)
        nn.init.zeros_(self.lr_denoise_conv.bias)
        nn.init.zeros_(self.upsample_head[-2].weight)
        nn.init.zeros_(self.upsample_head[-2].bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat0 = self.head(x)
        feat = feat0 + self.body_tail(self.body(feat0))

        # Step 1: Remove noise & blur in LR space first
        clean_lr = torch.clamp(x + self.lr_denoise_conv(feat), 0.0, 1.0)

        # Step 2: Upscale cleaned LR base + add learned 4x sub-pixel high-frequency residual
        base_hr = F.interpolate(clean_lr, scale_factor=self.scale_factor, mode="bicubic", align_corners=False)
        residual_hr = self.upsample_head(feat)
        return torch.clamp(base_hr + residual_hr, 0.0, 1.0)


class YellowStitcherNet(nn.Module):
    """
    Stage 2 Network (Yellow NN):
    Boundary seam-refinement network operating on overlapping HR Yellow strips (64px wide).
    Input channels (4): [R, G, B, Seam_Distance_Mask].
    """
    def __init__(self, in_channels: int = 4, base_channels: int = 32):
        super().__init__()
        self.enc1 = ResidualConvBlock(in_channels, base_channels)
        self.pool1 = nn.AvgPool2d(2)
        self.enc2 = ResidualConvBlock(base_channels, base_channels * 2)
        self.pool2 = nn.AvgPool2d(2)

        self.bottleneck = ResidualConvBlock(base_channels * 2, base_channels * 4)

        self.up2 = nn.ConvTranspose2d(base_channels * 4, base_channels * 2, kernel_size=2, stride=2)
        self.dec2 = ResidualConvBlock(base_channels * 4, base_channels * 2)

        self.up1 = nn.ConvTranspose2d(base_channels * 2, base_channels, kernel_size=2, stride=2)
        self.dec1 = ResidualConvBlock(base_channels * 2, base_channels)

        self.out_conv = nn.Conv2d(base_channels, 3, kernel_size=3, padding=1)
        nn.init.zeros_(self.out_conv.weight)
        nn.init.zeros_(self.out_conv.bias)

    def forward(self, x_with_mask: torch.Tensor) -> torch.Tensor:
        rgb_in = x_with_mask[:, :3, :, :]
        seam_mask = x_with_mask[:, 3:4, :, :]

        e1 = self.enc1(x_with_mask)
        e2 = self.enc2(self.pool1(e1))
        b = self.bottleneck(self.pool2(e2))

        d2 = self.up2(b)
        if d2.shape[-2:] != e2.shape[-2:]:
            d2 = F.interpolate(d2, size=e2.shape[-2:], mode="bilinear", align_corners=False)
        d2 = self.dec2(torch.cat([d2, e2], dim=1))

        d1 = self.up1(d2)
        if d1.shape[-2:] != e1.shape[-2:]:
            d1 = F.interpolate(d1, size=e1.shape[-2:], mode="bilinear", align_corners=False)
        d1 = self.dec1(torch.cat([d1, e1], dim=1))

        correction = self.out_conv(d1) * seam_mask
        return torch.clamp(rgb_in + correction, 0.0, 1.0)