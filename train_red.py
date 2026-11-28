import os
import torch
from torch.utils.data import DataLoader
from torchmetrics.image import PeakSignalNoiseRatio, StructuralSimilarityIndexMeasure
from tqdm import tqdm

from config import Config
from models import RedRestorerUNet
from dataset import DIV2KRedTileDataset
from dsp_degradation import dsp_restoration_loss

if torch.cuda.is_available():
    torch.backends.cudnn.benchmark = True


def train_stage1_red_nn():
    os.makedirs(Config.CHECKPOINT_DIR, exist_ok=True)
    device = Config.DEVICE
    hr_patch_size = Config.HR_TILE_SIZE + 2 * Config.HR_HALO
    lr_patch_size = Config.LR_TILE_SIZE + 2 * Config.LR_HALO
    print(
        f"[Stage 1 - Red 4x SR NN] Training on {device} "
        f"(LR={lr_patch_size}x{lr_patch_size} -> HR={hr_patch_size}x{hr_patch_size}, AMP={Config.USE_AMP})"
    )

    train_dataset = DIV2KRedTileDataset(
        Config.TRAIN_DIR, hr_tile_size=hr_patch_size, scale=Config.SR_SCALE, is_train=True
    )
    val_dataset = DIV2KRedTileDataset(
        Config.VAL_DIR, hr_tile_size=hr_patch_size, scale=Config.SR_SCALE, is_train=False
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=Config.RED_BATCH_SIZE,
        shuffle=True,
        num_workers=Config.NUM_WORKERS,
        pin_memory=Config.PIN_MEMORY,
        persistent_workers=Config.NUM_WORKERS > 0,
        drop_last=True,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=Config.RED_BATCH_SIZE,
        shuffle=False,
        num_workers=Config.NUM_WORKERS,
        pin_memory=Config.PIN_MEMORY,
        persistent_workers=Config.NUM_WORKERS > 0,
    )

    model = RedRestorerUNet(
        in_channels=3, base_channels=Config.RED_BASE_CHANNELS, scale_factor=Config.SR_SCALE
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=Config.RED_LR, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=Config.RED_EPOCHS, eta_min=1e-6)
    scaler = torch.amp.GradScaler("cuda", enabled=Config.USE_AMP)

    psnr_metric = PeakSignalNoiseRatio(data_range=1.0).to(device)
    ssim_metric = StructuralSimilarityIndexMeasure(data_range=1.0).to(device)
    best_psnr = 0.0

    for epoch in range(1, Config.RED_EPOCHS + 1):
        model.train()
        running_loss = 0.0
        optimizer.zero_grad(set_to_none=True)

        pbar = tqdm(train_loader, desc=f"Red 4x SR Epoch {epoch}/{Config.RED_EPOCHS}", leave=False)
        for step, (degraded_lr, clean_hr) in enumerate(pbar, start=1):
            degraded_lr = degraded_lr.to(device, non_blocking=True)
            clean_hr = clean_hr.to(device, non_blocking=True)

            with torch.amp.autocast("cuda", enabled=Config.USE_AMP):
                sr_hr = model(degraded_lr)
                loss = dsp_restoration_loss(
                    sr_hr,
                    clean_hr,
                    fft_weight=Config.FFT_LOSS_WEIGHT,
                    edge_weight=Config.EDGE_LOSS_WEIGHT,
                )
                loss_scaled = loss / Config.RED_GRAD_ACCUM

            scaler.scale(loss_scaled).backward()

            if step % Config.RED_GRAD_ACCUM == 0 or step == len(train_loader):
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)

            running_loss += loss.item()
            pbar.set_postfix(loss=f"{loss.item():.4f}")

        scheduler.step()

        # Validation on inner 256x256 HR core
        model.eval()
        val_psnr, val_ssim, count = 0.0, 0.0, 0
        hr_halo = Config.HR_HALO
        with torch.no_grad():
            for degraded_lr, clean_hr in val_loader:
                degraded_lr = degraded_lr.to(device, non_blocking=True)
                clean_hr = clean_hr.to(device, non_blocking=True)
                with torch.amp.autocast("cuda", enabled=Config.USE_AMP):
                    sr_hr = model(degraded_lr)
                sr_hr = sr_hr.float()  # metrics in FP32 (SSIM otherwise runs in FP16)
                if hr_halo > 0:
                    sr_hr = sr_hr[:, :, hr_halo:-hr_halo, hr_halo:-hr_halo]
                    clean_hr = clean_hr[:, :, hr_halo:-hr_halo, hr_halo:-hr_halo]
                bs = degraded_lr.size(0)
                val_psnr += psnr_metric(sr_hr, clean_hr).item() * bs
                val_ssim += ssim_metric(sr_hr, clean_hr).item() * bs
                count += bs

        avg_loss = running_loss / max(1, len(train_loader))
        avg_psnr = val_psnr / max(1, count)
        avg_ssim = val_ssim / max(1, count)
        print(f"Epoch {epoch:02d} | Loss: {avg_loss:.4f} | Val 4x PSNR: {avg_psnr:.2f} dB | Val SSIM: {avg_ssim:.4f}")

        if avg_psnr > best_psnr:
            best_psnr = avg_psnr
            torch.save(model.state_dict(), Config.RED_BEST_CKPT)
            print(f"  -> Saved new best Red 4x SR checkpoint ({best_psnr:.2f} dB)")


if __name__ == "__main__":
    train_stage1_red_nn()