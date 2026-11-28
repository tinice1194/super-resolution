import os
import torch
import torch.nn.functional as F
from torchmetrics.image import PeakSignalNoiseRatio, StructuralSimilarityIndexMeasure
from tqdm import tqdm

from config import Config
from models import RedRestorerUNet, YellowStitcherNet
from dataset import DIV2KFullValDataset
from utils_viz import (
    pad_to_grid_multiple,
    unpad_image,
    extract_red_tiles,
    assemble_red_tiles,
    apply_yellow_stitching,
    save_six_stage_references,
)


def _predict_red_batch(red_net: torch.nn.Module, batch_lr: torch.Tensor, use_tta: bool) -> torch.Tensor:
    """Runs Red 4x SR NN with optional 4x geometric self-ensemble."""
    if not use_tta:
        with torch.amp.autocast("cuda", enabled=Config.USE_AMP):
            return red_net(batch_lr).float()

    transforms = [
        (lambda x: x, lambda y: y),
        (lambda x: torch.flip(x, dims=[3]), lambda y: torch.flip(y, dims=[3])),
        (lambda x: torch.flip(x, dims=[2]), lambda y: torch.flip(y, dims=[2])),
        (lambda x: torch.rot90(x, k=2, dims=[2, 3]), lambda y: torch.rot90(y, k=2, dims=[2, 3])),
    ]
    b, c, h, w = batch_lr.shape
    scale = Config.SR_SCALE
    acc = torch.zeros((b, c, h * scale, w * scale), device=batch_lr.device, dtype=torch.float32)
    for fwd_fn, inv_fn in transforms:
        with torch.amp.autocast("cuda", enabled=Config.USE_AMP):
            pred_hr = red_net(fwd_fn(batch_lr)).float()
        acc += inv_fn(pred_hr)
    return acc / len(transforms)


def evaluate_full_pipeline():
    device = Config.DEVICE
    scale = Config.SR_SCALE
    print(f"[Full {scale}x Super-Resolution Evaluation] Running on {device} (LR Halo={Config.LR_HALO}px, TTA={Config.USE_TTA})")

    red_net = RedRestorerUNet(
        in_channels=3, base_channels=Config.RED_BASE_CHANNELS, scale_factor=scale
    ).to(device)
    yellow_net = YellowStitcherNet(in_channels=4, base_channels=Config.YELLOW_BASE_CHANNELS).to(device)

    red_ckpt = Config.RED_JOINT_CKPT if os.path.exists(Config.RED_JOINT_CKPT) else Config.RED_BEST_CKPT
    if os.path.exists(red_ckpt):
        red_net.load_state_dict(torch.load(red_ckpt, map_location=device))
        print(f"Loaded Stage 1 weights from {red_ckpt}")
    else:
        print(f"Warning: {red_ckpt} not found. Using untrained Red NN.")

    if os.path.exists(Config.YELLOW_BEST_CKPT):
        yellow_net.load_state_dict(torch.load(Config.YELLOW_BEST_CKPT, map_location=device))
        print(f"Loaded Stage 2 weights from {Config.YELLOW_BEST_CKPT}")
    else:
        print(f"Warning: {Config.YELLOW_BEST_CKPT} not found. Using untrained Yellow NN.")

    red_net.eval()
    yellow_net.eval()

    psnr_fn = PeakSignalNoiseRatio(data_range=1.0).to(device)
    ssim_fn = StructuralSimilarityIndexMeasure(data_range=1.0).to(device)

    val_dataset = DIV2KFullValDataset(Config.VAL_DIR, scale=scale)
    if len(val_dataset) == 0:
        print(f"No validation images found in {Config.VAL_DIR}.")
        return

    metrics = {
        "bicubic":    {"psnr": 0.0, "ssim": 0.0, "mae": 0.0, "rmse": 0.0},
        "red_only":   {"psnr": 0.0, "ssim": 0.0, "mae": 0.0, "rmse": 0.0},
        "red_yellow": {"psnr": 0.0, "ssim": 0.0, "mae": 0.0, "rmse": 0.0},
    }

    with torch.no_grad():
        for idx in tqdm(range(len(val_dataset)), desc=f"Evaluating Full {scale}x SR Images"):
            degraded_lr, clean_hr, _ = val_dataset[idx]
            deg_lr = degraded_lr.unsqueeze(0).to(device)
            gt_hr = clean_hr.unsqueeze(0).to(device)
            orig_hr_hw = (gt_hr.shape[2], gt_hr.shape[3])

            # 0. Mathematical 4x Bicubic baseline for comparison
            bicubic_hr = torch.clamp(
                F.interpolate(deg_lr, size=orig_hr_hw, mode="bicubic", align_corners=False), 0.0, 1.0
            )

            # 1. Pad LR image to exact multiple of 64x64
            deg_lr_padded, _ = pad_to_grid_multiple(deg_lr, tile_size=Config.LR_TILE_SIZE)

            # 2. Extract haloed 80x80 LR tiles & upscale 4x to 320x320 HR tiles
            lr_tiles, grid_shape = extract_red_tiles(
                deg_lr_padded, tile_size=Config.LR_TILE_SIZE, halo=Config.LR_HALO
            )
            hr_tiles = []
            for start in range(0, len(lr_tiles), Config.INFERENCE_BATCH_SIZE):
                batch = torch.cat(lr_tiles[start : start + Config.INFERENCE_BATCH_SIZE], dim=0)
                out_batch = _predict_red_batch(red_net, batch, use_tta=Config.USE_TTA)
                hr_tiles.extend(torch.split(out_batch, 1, dim=0))

            # 3. Crop 32px HR halos and assemble 256x256 HR cores
            red_hr_padded = assemble_red_tiles(
                hr_tiles, grid_shape, tile_size=Config.HR_TILE_SIZE, halo=Config.HR_HALO
            )

            # 4. Stage 2: Yellow NN boundary seam refinement on HR canvas
            with torch.amp.autocast("cuda", enabled=Config.USE_AMP):
                yellow_hr_padded = apply_yellow_stitching(
                    red_hr_padded,
                    yellow_net,
                    tile_size=Config.HR_TILE_SIZE,
                    strip_width=Config.YELLOW_STRIP_WIDTH,
                ).float()

            # 5. Crop back to original HR dimensions and compute metrics
            red_hr_unpad = unpad_image(red_hr_padded, orig_hr_hw)
            yel_hr_unpad = unpad_image(yellow_hr_padded, orig_hr_hw)

            for key, tensor_img in [("bicubic", bicubic_hr), ("red_only", red_hr_unpad), ("red_yellow", yel_hr_unpad)]:
                diff = tensor_img - gt_hr
                mse = torch.mean(diff ** 2).item()
                mae = torch.mean(torch.abs(diff)).item()

                metrics[key]["psnr"] += psnr_fn(tensor_img, gt_hr).item()
                metrics[key]["ssim"] += ssim_fn(tensor_img, gt_hr).item()
                metrics[key]["mae"]  += mae
                metrics[key]["rmse"] += mse ** 0.5

            if idx == 0:
                save_six_stage_references(
                    clean_hr_orig=gt_hr,
                    degraded_lr_orig=deg_lr,
                    degraded_lr_padded=deg_lr_padded,
                    red_sr_padded=red_hr_padded,
                    final_stitched_unpadded=yel_hr_unpad,
                    output_dir=Config.REF_OUTPUT_DIR,
                )

    n = len(val_dataset)
    print(f"\n--- Original HR vs. {scale}x Super-Resolution Evaluation ({n} full-res images) ---")
    for label, key in [
        ("1. 4x Bicubic Upscale    ", "bicubic"),
        ("2. After Stage 1 (Red 4x)", "red_only"),
        ("3. After Stage 2 (Yellow)", "red_yellow"),
    ]:
        m = metrics[key]
        print(
            f"{label} | Accuracy: PSNR = {m['psnr']/n:.2f} dB, SSIM = {m['ssim']/n:.4f} | "
            f"Error: MAE = {m['mae']/n:.4f}, RMSE = {m['rmse']/n:.4f} ({(m['rmse']/n)*255:.2f}/255 px)"
        )
    print(f"Saved 6 pipeline stage reference images to '{Config.REF_OUTPUT_DIR}/'.")


if __name__ == "__main__":
    evaluate_full_pipeline()