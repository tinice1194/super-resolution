import io
import math
import random
from PIL import Image
import torch
import torch.nn.functional as F
import torchvision.transforms.functional as TF
from config import Config


def generate_psf_kernel(kernel_size: int, blur_type: str, rng: random.Random) -> torch.Tensor:
    """Generates a normalized 2D Point Spread Function (PSF) FIR filter kernel."""
    ax = torch.arange(-kernel_size // 2 + 1.0, kernel_size // 2 + 1.0)
    xx, yy = torch.meshgrid(ax, ax, indexing="ij")

    if blur_type == "gaussian":
        sigma = rng.uniform(1.0, 2.2)
        kernel = torch.exp(-(xx ** 2 + yy ** 2) / (2.0 * sigma ** 2))

    elif blur_type == "defocus":
        radius = rng.uniform(1.8, kernel_size / 2.0)
        dist = torch.sqrt(xx ** 2 + yy ** 2)
        kernel = torch.clamp(radius + 0.5 - dist, min=0.0, max=1.0)

    elif blur_type == "sinc":
        cutoff = rng.uniform(0.28, 0.55)
        sx = torch.where(xx == 0, torch.ones_like(xx), torch.sin(math.pi * cutoff * xx) / (math.pi * cutoff * xx))
        sy = torch.where(yy == 0, torch.ones_like(yy), torch.sin(math.pi * cutoff * yy) / (math.pi * cutoff * yy))
        # periodic=False -> symmetric window. (The default periodic Hann window is
        # asymmetric and shifted the blurred image by up to ~0.4 HR px.)
        hann = torch.hann_window(kernel_size, periodic=False)
        window = hann.unsqueeze(1) * hann.unsqueeze(0)
        kernel = sx * sy * window

    elif blur_type == "motion":
        # Anti-aliased line PSF built from sample points placed symmetrically
        # about the kernel centre and splatted bilinearly, so the PSF centroid is
        # exactly (0, 0). (The old integer loop range(-L//2, L//2 + 1) was
        # one-sided and shifted every motion-blurred image by 0.5 HR px.)
        kernel = torch.zeros((kernel_size, kernel_size), dtype=torch.float32)
        angle = rng.uniform(0, math.pi)
        cos_a, sin_a = math.cos(angle), math.sin(angle)
        center = kernel_size // 2
        length = rng.randint(max(5, kernel_size // 2 + 1), kernel_size)
        half_len = (length - 1) / 2.0
        for t in torch.linspace(-half_len, half_len, steps=4 * length + 1).tolist():
            r = center + t * sin_a
            c = center + t * cos_a
            r0, c0 = math.floor(r), math.floor(c)
            fr, fc = r - r0, c - c0
            for dr, wr in ((0, 1.0 - fr), (1, fr)):
                for dc, wc in ((0, 1.0 - fc), (1, fc)):
                    rr, cc = r0 + dr, c0 + dc
                    if 0 <= rr < kernel_size and 0 <= cc < kernel_size:
                        kernel[rr, cc] += wr * wc
    else:
        kernel = torch.zeros((kernel_size, kernel_size), dtype=torch.float32)
        kernel[kernel_size // 2, kernel_size // 2] = 1.0

    kernel_sum = kernel.sum()
    if kernel_sum > 0:
        kernel = kernel / kernel_sum
    else:
        kernel[kernel_size // 2, kernel_size // 2] = 1.0
    return kernel


def _apply_jpeg_compression(img_tensor: torch.Tensor, quality: int) -> torch.Tensor:
    """Applies realistic 8x8 DCT JPEG compression artifacts via in-memory buffer."""
    was_3d = img_tensor.dim() == 3
    t = img_tensor if was_3d else img_tensor.squeeze(0)
    pil_img = TF.to_pil_image(torch.clamp(t, 0.0, 1.0).cpu())
    buf = io.BytesIO()
    pil_img.save(buf, format="JPEG", quality=quality)
    buf.seek(0)
    with Image.open(buf) as compressed:
        out = TF.to_tensor(compressed.convert("RGB")).to(img_tensor.device, dtype=img_tensor.dtype)
    return out if was_3d else out.unsqueeze(0)


def apply_dsp_degradation(
    clean_hr: torch.Tensor,
    scale: int = Config.SR_SCALE,
    seed: int = None,
) -> torch.Tensor:
    """
    4x Super-Resolution DSP Acquisition Model (HR [3, H, W] -> LR [3, H/4, W/4]):
      1. Mandatory 2D FIR Optical / Motion Blur on HR signal
      2. Anti-aliased Bicubic Decimation by factor `scale` (4x downsampling)
      3. Mandatory Additive White Gaussian Noise (AWGN) on LR sensor readout
      4. Optional Multiplicative Speckle Noise & JPEG DCT compression artifacts
    """
    rng = random.Random(seed) if seed is not None else random
    # Seeded (validation) -> private generator for reproducible noise.
    # Unseeded (training) -> gen=None, i.e. torch's global RNG, which PyTorch
    # seeds differently in every DataLoader worker. (A fresh, unseeded
    # torch.Generator() always starts from the same constant seed, so every
    # training sample previously received the IDENTICAL noise field.)
    if seed is not None:
        gen = torch.Generator(device=clean_hr.device)
        gen.manual_seed(seed)
    else:
        gen = None

    was_3d = clean_hr.dim() == 3
    x = clean_hr.unsqueeze(0) if was_3d else clean_hr.clone()
    _, c, h, w = x.shape

    # 1. Mandatory 2D FIR Spatial Blur on HR image
    k_size = rng.choice([5, 7, 9])
    b_type = rng.choice(["gaussian", "defocus", "sinc", "motion"])
    psf = generate_psf_kernel(k_size, b_type, rng).to(x.device, dtype=x.dtype)
    weight = psf.view(1, 1, k_size, k_size).repeat(c, 1, 1, 1)
    pad = k_size // 2
    x_padded = F.pad(x, (pad, pad, pad, pad), mode="reflect")
    x = F.conv2d(x_padded, weight, groups=c)

    # 2. Anti-aliased 4x Spatial Decimation (HR -> LR)
    if scale > 1:
        lr_h, lr_w = h // scale, w // scale
        x = F.interpolate(x, size=(lr_h, lr_w), mode="bicubic", align_corners=False, antialias=True)

    # 3. Mandatory Additive White Gaussian Noise (AWGN on 100% of LR samples)
    sigma_awgn = rng.uniform(0.015, 0.045)
    noise = torch.randn(x.shape, generator=gen, device=x.device, dtype=x.dtype) * sigma_awgn
    x = x + noise

    # 4. Optional Multiplicative Speckle Noise
    if rng.random() < 0.45:
        sigma_speckle = rng.uniform(0.015, 0.04)
        speckle = torch.randn(x.shape, generator=gen, device=x.device, dtype=x.dtype) * sigma_speckle
        x = x + x * speckle

    x = torch.clamp(x, 0.0, 1.0)

    # 5. Optional JPEG Compression Artifacts on LR image
    if was_3d and rng.random() < 0.35:
        jpeg_q = rng.randint(60, 95)
        x = _apply_jpeg_compression(x, quality=jpeg_q)

    return x.squeeze(0) if was_3d else x


def _sobel_gradient_map(img: torch.Tensor) -> torch.Tensor:
    """Computes horizontal and vertical Sobel edge gradients for sharpness supervision."""
    kx = torch.tensor([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]], device=img.device, dtype=img.dtype)
    ky = torch.tensor([[-1.0, -2.0, -1.0], [0.0, 0.0, 0.0], [1.0, 2.0, 1.0]], device=img.device, dtype=img.dtype)
    c = img.shape[1]
    wx = kx.view(1, 1, 3, 3).repeat(c, 1, 1, 1)
    wy = ky.view(1, 1, 3, 3).repeat(c, 1, 1, 1)
    padded = F.pad(img, (1, 1, 1, 1), mode="reflect")
    gx = F.conv2d(padded, wx, groups=c)
    gy = F.conv2d(padded, wy, groups=c)
    return torch.cat([gx, gy], dim=1)


def dsp_restoration_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    fft_weight: float = 0.02,
    edge_weight: float = 0.05,
) -> torch.Tensor:
    """
    Combined Multi-Domain HR Loss:
      1. Charbonnier Spatial L1 Loss (prioritizes clean, noise-free surfaces)
      2. Sobel Edge-Gradient L1 Loss (sharp edge recovery)
      3. 2D FFT Log-Spectral Magnitude Loss (high-frequency detail preservation)
    """
    eps = 1e-3
    charbonnier = torch.mean(torch.sqrt((pred - target) ** 2 + eps ** 2))

    pred_edges = _sobel_gradient_map(pred.float())
    target_edges = _sobel_gradient_map(target.float())
    edge_loss = F.l1_loss(pred_edges, target_edges)

    pred_fft = torch.fft.rfft2(pred.float(), norm="ortho")
    target_fft = torch.fft.rfft2(target.float(), norm="ortho")
    fft_loss = F.l1_loss(torch.log1p(torch.abs(pred_fft)), torch.log1p(torch.abs(target_fft)))

    return charbonnier + (edge_weight * edge_loss) + (fft_weight * fft_loss)