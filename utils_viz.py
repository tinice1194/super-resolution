import os
import torch
import torch.nn.functional as F
import torchvision.transforms.functional as TF
from PIL import Image, ImageDraw
from config import Config


def pad_to_grid_multiple(img: torch.Tensor, tile_size: int = Config.LR_TILE_SIZE):
    """Reflect-pads a [B, 3, H, W] image so H and W are exact multiples of tile_size."""
    _, _, h, w = img.shape
    pad_h = (tile_size - (h % tile_size)) % tile_size
    pad_w = (tile_size - (w % tile_size)) % tile_size
    if pad_h > 0 or pad_w > 0:
        img_padded = F.pad(img, (0, pad_w, 0, pad_h), mode="reflect")
    else:
        img_padded = img
    return img_padded, (h, w)


def unpad_image(img_padded: torch.Tensor, orig_hw: tuple) -> torch.Tensor:
    """Crops padded tensor back to original (H, W)."""
    orig_h, orig_w = orig_hw
    return img_padded[:, :, :orig_h, :orig_w]


def extract_red_tiles(
    img_padded: torch.Tensor,
    tile_size: int = Config.LR_TILE_SIZE,
    halo: int = Config.LR_HALO,
):
    """
    Splits an LR [B, 3, H_pad, W_pad] image into non-overlapping core LR tiles
    padded with a `halo`-pixel reflection border (e.g., 80x80 for 64x64 LR cores).
    """
    _, _, h_pad, w_pad = img_padded.shape
    rows = h_pad // tile_size
    cols = w_pad // tile_size

    if halo > 0:
        canvas = F.pad(img_padded, (halo, halo, halo, halo), mode="reflect")
    else:
        canvas = img_padded

    span = tile_size + 2 * halo
    tiles = []
    for r in range(rows):
        for c in range(cols):
            y0 = r * tile_size
            x0 = c * tile_size
            tiles.append(canvas[:, :, y0 : y0 + span, x0 : x0 + span])
    return tiles, (rows, cols)


def assemble_red_tiles(
    tiles: list,
    grid_shape: tuple,
    tile_size: int = Config.HR_TILE_SIZE,
    halo: int = Config.HR_HALO,
) -> torch.Tensor:
    """Crops the HR halo borders (32px) and reassembles inner 256x256 HR cores into [B, 3, H_hr, W_hr]."""
    rows, cols = grid_shape
    b, c, _, _ = tiles[0].shape
    device = tiles[0].device
    dtype = tiles[0].dtype

    canvas = torch.zeros((b, c, rows * tile_size, cols * tile_size), device=device, dtype=dtype)
    idx = 0
    for r in range(rows):
        for c_idx in range(cols):
            tile = tiles[idx]
            if halo > 0:
                tile = tile[:, :, halo:-halo, halo:-halo]
            canvas[:, :, r * tile_size : (r + 1) * tile_size, c_idx * tile_size : (c_idx + 1) * tile_size] = tile
            idx += 1
    return canvas


def build_seam_distance_mask(strip_h: int, strip_w: int, is_vertical_seam: bool, device, dtype) -> torch.Tensor:
    """Creates a [1, 1, strip_h, strip_w] Tukey/raised-cosine positional mask peaking at 1.0 on the seam."""
    length = strip_w if is_vertical_seam else strip_h
    coords = torch.linspace(-1.0, 1.0, steps=length, device=device, dtype=dtype)
    profile = 0.5 * (1.0 + torch.cos(torch.pi * coords))
    if is_vertical_seam:
        return profile.view(1, 1, 1, strip_w).expand(1, 1, strip_h, strip_w)
    return profile.view(1, 1, strip_h, 1).expand(1, 1, strip_h, strip_w)


def extract_yellow_seam_strips(
    canvas: torch.Tensor,
    tile_size: int = Config.HR_TILE_SIZE,
    strip_width: int = Config.YELLOW_STRIP_WIDTH,
):
    """Extracts all interior vertical and horizontal Yellow seam strips along HR Red tile borders."""
    b, _, h_pad, w_pad = canvas.shape
    rows = h_pad // tile_size
    cols = w_pad // tile_size
    half = strip_width // 2

    strips = []
    meta = []

    if cols > 1:
        v_mask = build_seam_distance_mask(tile_size, strip_width, True, canvas.device, canvas.dtype).expand(b, -1, -1, -1)
        for r in range(rows):
            y0, y1 = r * tile_size, (r + 1) * tile_size
            for c in range(1, cols):
                seam_x = c * tile_size
                x0, x1 = seam_x - half, seam_x + half
                rgb_strip = canvas[:, :, y0:y1, x0:x1]
                strips.append(torch.cat([rgb_strip, v_mask], dim=1))
                meta.append(("v", y0, y1, x0, x1))

    if rows > 1:
        h_mask = build_seam_distance_mask(strip_width, tile_size, False, canvas.device, canvas.dtype).expand(b, -1, -1, -1)
        for r in range(1, rows):
            seam_y = r * tile_size
            y0, y1 = seam_y - half, seam_y + half
            for c in range(cols):
                x0, x1 = c * tile_size, (c + 1) * tile_size
                rgb_strip = canvas[:, :, y0:y1, x0:x1]
                strips.append(torch.cat([rgb_strip, h_mask], dim=1))
                meta.append(("h", y0, y1, x0, x1))

    return strips, meta


def apply_yellow_stitching(
    canvas: torch.Tensor,
    yellow_net: torch.nn.Module,
    tile_size: int = Config.HR_TILE_SIZE,
    strip_width: int = Config.YELLOW_STRIP_WIDTH,
) -> torch.Tensor:
    """Applies Stage 2 Yellow NN refinement to every interior HR Red tile boundary seam."""
    strips, meta = extract_yellow_seam_strips(canvas, tile_size=tile_size, strip_width=strip_width)
    if len(strips) == 0:
        return canvas

    stitched = canvas.clone()
    v_indices = [i for i, m in enumerate(meta) if m[0] == "v"]
    h_indices = [i for i, m in enumerate(meta) if m[0] == "h"]

    if v_indices:
        v_batch = torch.cat([strips[i] for i in v_indices], dim=0)
        v_refined = yellow_net(v_batch)
        b = canvas.shape[0]
        for idx_pos, strip_idx in enumerate(v_indices):
            _, y0, y1, x0, x1 = meta[strip_idx]
            stitched[:, :, y0:y1, x0:x1] = v_refined[idx_pos * b : (idx_pos + 1) * b]

    if h_indices:
        refreshed_strips, _ = extract_yellow_seam_strips(stitched, tile_size=tile_size, strip_width=strip_width)
        h_batch = torch.cat([refreshed_strips[i] for i in h_indices], dim=0)
        h_refined = yellow_net(h_batch)
        b = canvas.shape[0]
        for idx_pos, strip_idx in enumerate(h_indices):
            _, y0, y1, x0, x1 = meta[strip_idx]
            stitched[:, :, y0:y1, x0:x1] = h_refined[idx_pos * b : (idx_pos + 1) * b]

    return stitched


def tensor_to_pil(tensor: torch.Tensor) -> Image.Image:
    if tensor.dim() == 4:
        tensor = tensor[0]
    return TF.to_pil_image(torch.clamp(tensor.detach().cpu(), 0.0, 1.0))


def draw_grid_overlay(
    img_tensor: torch.Tensor,
    tile_size: int,
    strip_width: int = Config.YELLOW_STRIP_WIDTH,
    draw_red: bool = True,
    draw_yellow: bool = False,
) -> Image.Image:
    """Draws Red section borders and/or Yellow seam strips for diagnostic visualization."""
    pil_img = tensor_to_pil(img_tensor).convert("RGBA")
    overlay = Image.new("RGBA", pil_img.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    w, h = pil_img.size
    half = strip_width // 2

    if draw_yellow:
        for x in range(tile_size, w, tile_size):
            draw.rectangle([x - half, 0, x + half, h], fill=(255, 225, 0, 75), outline=(255, 200, 0, 180), width=1)
        for y in range(tile_size, h, tile_size):
            draw.rectangle([0, y - half, w, y + half], fill=(255, 225, 0, 75), outline=(255, 200, 0, 180), width=1)

    if draw_red:
        for x in range(0, w + 1, tile_size):
            draw.line([(min(x, w - 1), 0), (min(x, w - 1), h)], fill=(255, 45, 45, 210), width=2)
        for y in range(0, h + 1, tile_size):
            draw.line([(0, min(y, h - 1)), (w, min(y, h - 1))], fill=(255, 45, 45, 210), width=2)

    return Image.alpha_composite(pil_img, overlay).convert("RGB")


def save_six_stage_references(
    clean_hr_orig: torch.Tensor,
    degraded_lr_orig: torch.Tensor,
    degraded_lr_padded: torch.Tensor,
    red_sr_padded: torch.Tensor,
    final_stitched_unpadded: torch.Tensor,
    output_dir: str = Config.REF_OUTPUT_DIR,
):
    """Saves 1 reference image per pipeline stage (LR inputs + 4x HR outputs)."""
    os.makedirs(output_dir, exist_ok=True)
    tensor_to_pil(clean_hr_orig).save(os.path.join(output_dir, "1_original_clean_hr.png"))
    tensor_to_pil(degraded_lr_orig).save(os.path.join(output_dir, "2_degraded_blur_noisy_lr.png"))
    draw_grid_overlay(degraded_lr_padded, tile_size=Config.LR_TILE_SIZE, draw_red=True, draw_yellow=False).save(
        os.path.join(output_dir, "3_before_red_nn_lr_grid.png")
    )
    tensor_to_pil(red_sr_padded).save(os.path.join(output_dir, "4_after_red_nn_4x_hr_tiles.png"))
    draw_grid_overlay(red_sr_padded, tile_size=Config.HR_TILE_SIZE, draw_red=True, draw_yellow=True).save(
        os.path.join(output_dir, "5_before_yellow_nn_hr_seams.png")
    )
    tensor_to_pil(final_stitched_unpadded).save(os.path.join(output_dir, "6_after_yellow_nn_4x_final.png"))