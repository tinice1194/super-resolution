import os
import torch


class Config:
    # Paths
    TRAIN_DIR = "data/train_HR"
    VAL_DIR = "data/val_HR"
    CHECKPOINT_DIR = "checkpoints"
    REF_OUTPUT_DIR = "reference_outputs"

    RED_BEST_CKPT = os.path.join(CHECKPOINT_DIR, "red_sr4x_best.pth")
    RED_JOINT_CKPT = os.path.join(CHECKPOINT_DIR, "red_sr4x_joint.pth")
    YELLOW_BEST_CKPT = os.path.join(CHECKPOINT_DIR, "yellow_stitcher_sr4x_best.pth")

    # Hardware & Windows 11 DataLoader Settings (8 GB VRAM / 32 GB RAM)
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    USE_AMP = torch.cuda.is_available()
    NUM_WORKERS = 2
    PIN_MEMORY = torch.cuda.is_available()
    CACHE_IN_RAM = True

    # 4x Super-Resolution Tiling, Halo & Seam Geometry
    SR_SCALE = 4
    LR_TILE_SIZE = 64                              # LR core tile size (64x64)
    LR_HALO = 8                                    # 8px LR reflection halo -> 80x80 U-Net input
    HR_TILE_SIZE = LR_TILE_SIZE * SR_SCALE         # 256x256 HR core tile size
    HR_HALO = LR_HALO * SR_SCALE                   # 32px HR halo -> 320x320 Stage 1 output
    YELLOW_STRIP_WIDTH = 64                        # 64px HR seam strip width (32px each side)

    # Model Capacities (~2.8 GB peak VRAM with AMP=True, Batch=8)
    RED_BASE_CHANNELS = 64
    YELLOW_BASE_CHANNELS = 32

    # Stage 1 (Red 4x SR NN) Training Hyperparameters — Same 25 epochs
    RED_EPOCHS = 25
    RED_REPEAT = 8                                 # random crops per image per epoch (800 steps/epoch)
    RED_BATCH_SIZE = 8
    RED_GRAD_ACCUM = 1
    RED_LR = 3e-4

    # Stage 2 (Yellow Stitcher NN) + Joint Fine-Tuning — Same 12 + 3 epochs
    YELLOW_EPOCHS = 12
    JOINT_FINETUNE_EPOCHS = 3
    YELLOW_REPEAT = 4                              # random 2x2 grids per image per epoch (400 steps/epoch)
    YELLOW_BATCH_SIZE = 8
    YELLOW_GRAD_ACCUM = 1
    YELLOW_LR = 3e-4
    JOINT_RED_LR = 1e-5

    # Multi-Domain Loss Weights (prioritize noise-free spatial fidelity first)
    FFT_LOSS_WEIGHT = 0.02
    EDGE_LOSS_WEIGHT = 0.05

    # Inference Settings
    INFERENCE_BATCH_SIZE = 8
    USE_TTA = True
    VALID_EXTENSIONS = (".png", ".jpg", ".jpeg", ".bmp")