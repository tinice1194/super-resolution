import math
import os
import torch
from torch.utils.data import DataLoader
from torchmetrics.image import PeakSignalNoiseRatio, StructuralSimilarityIndexMeasure
from tqdm import tqdm

from config import Config
from models import RedRestorerUNet, YellowStitcherNet
from dataset import DIV2KYellowGridDataset
from dsp_degradation import dsp_restoration_loss
from utils_viz import extract_red_tiles, assemble_red_tiles, apply_yellow_stitching

if torch.cuda.is_available():
    torch.backends.cudnn.benchmark = True


def _run_stage1_on_grid(degraded_lr_grid: torch.Tensor, red_net: torch.nn.Module, grad_enabled: bool) -> torch.Tensor:
    """Splits a [B, 3, 128, 128] LR grid into 4 haloed 80x80 LR tiles, upscales 4x, and assembles 256x256 HR cores."""
    lr_tiles, grid_shape = extract_red_tiles(
        degraded_lr_grid, tile_size=Config.LR_TILE_SIZE, halo=Config.LR_HALO
    )
    context = torch.enable_grad() if grad_enabled else torch.no_grad()
    with context:
        with torch.amp.autocast("cuda", enabled=Config.USE_AMP):
            hr_tiles = [red_net(t) for t in lr_tiles]
    return assemble_red_tiles(
        hr_tiles,
        grid_shape,
        tile_size=Config.HR_TILE_SIZE,
        halo=Config.HR_HALO,
    )


def train_stage2_yellow_nn():
    os.makedirs(Config.CHECKPOINT_DIR, exist_ok=True)
    device = Config.DEVICE
    total_epochs = Config.YELLOW_EPOCHS + Config.JOINT_FINETUNE_EPOCHS
    print(f"[Stage 2 - Yellow HR Stitcher] Training on {device} (Stage2={Config.YELLOW_EPOCHS} ep + Joint={Config.JOINT_FINETUNE_EPOCHS} ep)")

    if not os.path.exists(Config.RED_BEST_CKPT):
        raise FileNotFoundError(f"Missing Stage 1 checkpoint at {Config.RED_BEST_CKPT}. Run train_red.py first.")

    red_net = RedRestorerUNet(
        in_channels=3, base_channels=Config.RED_BASE_CHANNELS, scale_factor=Config.SR_SCALE
    ).to(device)
    red_net.load_state_dict(torch.load(Config.RED_BEST_CKPT, map_location=device))
    red_net.eval()
    for p in red_net.parameters():
        p.requires_grad = False

    yellow_net = YellowStitcherNet(in_channels=4, base_channels=Config.YELLOW_BASE_CHANNELS).to(device)

    train_dataset = DIV2KYellowGridDataset(
        Config.TRAIN_DIR, hr_tile_size=Config.HR_TILE_SIZE, scale=Config.SR_SCALE, is_train=True
    )
    val_dataset = DIV2KYellowGridDataset(
        Config.VAL_DIR, hr_tile_size=Config.HR_TILE_SIZE, scale=Config.SR_SCALE, is_train=False
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=Config.YELLOW_BATCH_SIZE,
        shuffle=True,
        num_workers=Config.NUM_WORKERS,
        pin_memory=Config.PIN_MEMORY,
        persistent_workers=Config.NUM_WORKERS > 0,
        drop_last=True,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=Config.YELLOW_BATCH_SIZE,
        shuffle=False,
        num_workers=Config.NUM_WORKERS,
        pin_memory=Config.PIN_MEMORY,
        persistent_workers=Config.NUM_WORKERS > 0,
    )

    optimizer = torch.optim.AdamW(yellow_net.parameters(), lr=Config.YELLOW_LR, weight_decay=1e-4)
    # Cosine over the 12 Yellow-only epochs (the joint phase builds its own schedule).
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=Config.YELLOW_EPOCHS, eta_min=1e-6)
    scaler = torch.amp.GradScaler("cuda", enabled=Config.USE_AMP)

    psnr_metric = PeakSignalNoiseRatio(data_range=1.0).to(device)
    ssim_metric = StructuralSimilarityIndexMeasure(data_range=1.0).to(device)
    best_psnr = 0.0
    joint_started = False

    for epoch in range(1, total_epochs + 1):
        if epoch > Config.YELLOW_EPOCHS and not joint_started:
            joint_started = True
            print(f"\n[Joint Fine-Tuning] Unfreezing Stage 1 (lr={Config.JOINT_RED_LR}) + Stage 2...")
            del optimizer, scheduler
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

            for p in red_net.parameters():
                p.requires_grad = True
            optimizer = torch.optim.AdamW(
                [
                    {"params": yellow_net.parameters(), "lr": Config.YELLOW_LR * 0.25},
                    {"params": red_net.parameters(), "lr": Config.JOINT_RED_LR},
                ],
                weight_decay=1e-4,
            )
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer, T_max=Config.JOINT_FINETUNE_EPOCHS, eta_min=1e-6
            )

        red_net.train() if joint_started else red_net.eval()
        yellow_net.train()
        running_loss = 0.0
        optimizer.zero_grad(set_to_none=True)

        phase_tag = "Joint" if joint_started else "Yellow NN"
        pbar = tqdm(train_loader, desc=f"{phase_tag} Epoch {epoch}/{total_epochs}", leave=False)
        for step, (degraded_lr_grid, clean_hr_grid) in enumerate(pbar, start=1):
            degraded_lr_grid = degraded_lr_grid.to(device, non_blocking=True)
            clean_hr_grid = clean_hr_grid.to(device, non_blocking=True)

            bs = degraded_lr_grid.size(0)
            micro_bs = 4 if joint_started else bs
            num_chunks = math.ceil(bs / micro_bs)
            batch_loss_val = 0.0

            for start_idx in range(0, bs, micro_bs):
                deg_chunk = degraded_lr_grid[start_idx : start_idx + micro_bs]
                clean_chunk = clean_hr_grid[start_idx : start_idx + micro_bs]

                stage1_hr_grid = _run_stage1_on_grid(deg_chunk, red_net, grad_enabled=joint_started)

                with torch.amp.autocast("cuda", enabled=Config.USE_AMP):
                    stitched_hr_grid = apply_yellow_stitching(
                        stage1_hr_grid,
                        yellow_net,
                        tile_size=Config.HR_TILE_SIZE,
                        strip_width=Config.YELLOW_STRIP_WIDTH,
                    )
                    loss = dsp_restoration_loss(
                        stitched_hr_grid,
                        clean_chunk,
                        fft_weight=Config.FFT_LOSS_WEIGHT,
                        edge_weight=Config.EDGE_LOSS_WEIGHT,
                    )
                    loss_scaled = loss / (num_chunks * Config.YELLOW_GRAD_ACCUM)

                scaler.scale(loss_scaled).backward()
                batch_loss_val += loss.item() / num_chunks

            if step % Config.YELLOW_GRAD_ACCUM == 0 or step == len(train_loader):
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)

            running_loss += batch_loss_val
            pbar.set_postfix(loss=f"{batch_loss_val:.4f}")

        scheduler.step()

        # Validation
        red_net.eval()
        yellow_net.eval()
        val_psnr, val_ssim, count = 0.0, 0.0, 0
        with torch.no_grad():
            for degraded_lr_grid, clean_hr_grid in val_loader:
                degraded_lr_grid = degraded_lr_grid.to(device, non_blocking=True)
                clean_hr_grid = clean_hr_grid.to(device, non_blocking=True)
                stage1_hr_grid = _run_stage1_on_grid(degraded_lr_grid, red_net, grad_enabled=False)
                with torch.amp.autocast("cuda", enabled=Config.USE_AMP):
                    stitched_hr_grid = apply_yellow_stitching(
                        stage1_hr_grid,
                        yellow_net,
                        tile_size=Config.HR_TILE_SIZE,
                        strip_width=Config.YELLOW_STRIP_WIDTH,
                    )
                stitched_hr_grid = stitched_hr_grid.float()  # metrics in FP32
                bs_val = degraded_lr_grid.size(0)
                val_psnr += psnr_metric(stitched_hr_grid, clean_hr_grid).item() * bs_val
                val_ssim += ssim_metric(stitched_hr_grid, clean_hr_grid).item() * bs_val
                count += bs_val

        avg_loss = running_loss / max(1, len(train_loader))
        avg_psnr = val_psnr / max(1, count)
        avg_ssim = val_ssim / max(1, count)
        print(f"Epoch {epoch:02d} [{phase_tag}] | Loss: {avg_loss:.4f} | Val 4x PSNR: {avg_psnr:.2f} dB | Val SSIM: {avg_ssim:.4f}")

        if avg_psnr > best_psnr:
            best_psnr = avg_psnr
            torch.save(yellow_net.state_dict(), Config.YELLOW_BEST_CKPT)
            if joint_started:
                torch.save(red_net.state_dict(), Config.RED_JOINT_CKPT)
            print(f"  -> Saved new best Yellow NN checkpoint ({best_psnr:.2f} dB)")


if __name__ == "__main__":
    train_stage2_yellow_nn()