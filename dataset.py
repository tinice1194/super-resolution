import atexit
import os
import random
import uuid
from multiprocessing import shared_memory
from PIL import Image
import torch
from torch.utils.data import Dataset
import torchvision.transforms.functional as TF
from tqdm import tqdm

from config import Config
from dsp_degradation import apply_dsp_degradation


def _list_images(directory: str):
    if not os.path.exists(directory):
        return []
    return sorted([
        os.path.join(directory, f)
        for f in os.listdir(directory)
        if f.lower().endswith(Config.VALID_EXTENSIONS)
    ])


def _load_image_uint8(path: str) -> torch.Tensor:
    """Loads an RGB image as a contiguous [3, H, W] uint8 tensor."""
    with Image.open(path) as img:
        return TF.pil_to_tensor(img.convert("RGB")).contiguous()


class SharedRAMImageCache:
    """
    Packs all DIV2K uint8 images into ONE single OS SharedMemory segment.
    Prevents Windows `spawn` DataLoader workers from duplicating ~7 GB per worker.
    """
    def __init__(self, image_paths: list, label: str):
        tensors = [
            _load_image_uint8(p)
            for p in tqdm(image_paths, desc=f"Caching {label} DIV2K in RAM")
        ]
        self.meta = []
        offset = 0
        for t in tensors:
            c, h, w = t.shape
            nbytes = t.numel()
            self.meta.append((offset, nbytes, c, h, w))
            offset += nbytes

        self.total_bytes = max(1, offset)
        self.shm_name = f"div2k_{label.lower()}_{uuid.uuid4().hex[:8]}"
        self._owner_shm = shared_memory.SharedMemory(name=self.shm_name, create=True, size=self.total_bytes)
        self._worker_shm = None

        buf_view = torch.frombuffer(self._owner_shm.buf, dtype=torch.uint8)
        for t, (off, nbytes, _, _, _) in zip(tensors, self.meta):
            buf_view[off : off + nbytes].copy_(t.view(-1))
        del tensors

        atexit.register(self.cleanup)

    def get(self, idx: int) -> torch.Tensor:
        if self._owner_shm is not None:
            buf = self._owner_shm.buf
        else:
            if self._worker_shm is None:
                self._worker_shm = shared_memory.SharedMemory(name=self.shm_name, create=False)
            buf = self._worker_shm.buf

        off, nbytes, c, h, w = self.meta[idx]
        return torch.frombuffer(buf, dtype=torch.uint8, count=nbytes, offset=off).view(c, h, w)

    def __getstate__(self):
        return {"meta": self.meta, "total_bytes": self.total_bytes, "shm_name": self.shm_name}

    def __setstate__(self, state):
        self.meta = state["meta"]
        self.total_bytes = state["total_bytes"]
        self.shm_name = state["shm_name"]
        self._owner_shm = None
        self._worker_shm = None

    def cleanup(self):
        if getattr(self, "_worker_shm", None) is not None:
            try:
                self._worker_shm.close()
            except Exception:
                pass
            self._worker_shm = None
        if getattr(self, "_owner_shm", None) is not None:
            # close() can raise BufferError while tensors still view the buffer;
            # unlink separately so the segment is never leaked (matters on Linux).
            try:
                self._owner_shm.close()
            except Exception:
                pass
            try:
                self._owner_shm.unlink()
            except Exception:
                pass
            self._owner_shm = None


def _random_crop_and_augment_tensor(img_u8: torch.Tensor, crop_size: int) -> torch.Tensor:
    """Performs fast tensor-native random cropping and geometric augmentations."""
    _, h, w = img_u8.shape
    if h < crop_size or w < crop_size:
        img_u8 = TF.resize(img_u8, [max(h, crop_size), max(w, crop_size)], antialias=True)
        _, h, w = img_u8.shape

    top = random.randint(0, h - crop_size)
    left = random.randint(0, w - crop_size)
    patch = img_u8[:, top : top + crop_size, left : left + crop_size]

    if random.random() < 0.5:
        patch = torch.flip(patch, dims=[2])
    if random.random() < 0.5:
        patch = torch.flip(patch, dims=[1])
    rot_k = random.randint(0, 3)
    if rot_k > 0:
        patch = torch.rot90(patch, k=rot_k, dims=[1, 2])

    return patch.contiguous().to(torch.float32).div_(255.0)


def _center_crop_tensor(img_u8: torch.Tensor, crop_size: int) -> torch.Tensor:
    """Deterministic center crop for validation (upsizes images smaller than crop_size)."""
    _, h, w = img_u8.shape
    if h < crop_size or w < crop_size:
        img_u8 = TF.resize(img_u8, [max(h, crop_size), max(w, crop_size)], antialias=True)
        _, h, w = img_u8.shape
    top = (h - crop_size) // 2
    left = (w - crop_size) // 2
    patch = img_u8[:, top : top + crop_size, left : left + crop_size]
    return patch.contiguous().to(torch.float32).div_(255.0)


class DIV2KRedTileDataset(Dataset):
    """
    Phase 1 4x SR Dataset: Yields (degraded_lr [80x80], clean_hr [320x320]).
    Samples Config.RED_REPEAT (8) random crops per image per epoch during training
    (6,400 crops = 800 steps/epoch = 20,000 steps in 25 epochs).
    """
    def __init__(
        self,
        hr_dir: str,
        hr_tile_size: int = Config.HR_TILE_SIZE + 2 * Config.HR_HALO,
        scale: int = Config.SR_SCALE,
        is_train: bool = True,
        cache_in_ram: bool = Config.CACHE_IN_RAM,
    ):
        self.image_paths = _list_images(hr_dir)
        self.hr_tile_size = hr_tile_size
        self.scale = scale
        self.is_train = is_train
        self.ram_cache = None

        if cache_in_ram and len(self.image_paths) > 0:
            split_label = "Train" if is_train else "Val"
            self.ram_cache = SharedRAMImageCache(self.image_paths, label=split_label)

    def __len__(self) -> int:
        repeat = Config.RED_REPEAT if self.is_train else 1
        return len(self.image_paths) * repeat

    def __getitem__(self, idx: int):
        real_idx = idx % len(self.image_paths)
        img_u8 = self.ram_cache.get(real_idx) if self.ram_cache is not None else _load_image_uint8(self.image_paths[real_idx])

        if self.is_train:
            clean_hr = _random_crop_and_augment_tensor(img_u8, self.hr_tile_size)
            degraded_lr = apply_dsp_degradation(clean_hr, scale=self.scale)
        else:
            clean_hr = _center_crop_tensor(img_u8, self.hr_tile_size)
            degraded_lr = apply_dsp_degradation(clean_hr, scale=self.scale, seed=1000 + real_idx)

        return degraded_lr, clean_hr


class DIV2KYellowGridDataset(Dataset):
    """
    Phase 2 4x SR Dataset: Yields 2x2 grids (degraded_lr [128x128], clean_hr [512x512]).
    Samples Config.YELLOW_REPEAT (4) random grids per image per epoch during training.
    """
    def __init__(
        self,
        hr_dir: str,
        hr_tile_size: int = Config.HR_TILE_SIZE,
        scale: int = Config.SR_SCALE,
        is_train: bool = True,
        cache_in_ram: bool = Config.CACHE_IN_RAM,
    ):
        self.image_paths = _list_images(hr_dir)
        self.hr_grid_size = hr_tile_size * 2
        self.scale = scale
        self.is_train = is_train
        self.ram_cache = None

        if cache_in_ram and len(self.image_paths) > 0:
            split_label = "Train_Grid" if is_train else "Val_Grid"
            self.ram_cache = SharedRAMImageCache(self.image_paths, label=split_label)

    def __len__(self) -> int:
        repeat = Config.YELLOW_REPEAT if self.is_train else 1
        return len(self.image_paths) * repeat

    def __getitem__(self, idx: int):
        real_idx = idx % len(self.image_paths)
        img_u8 = self.ram_cache.get(real_idx) if self.ram_cache is not None else _load_image_uint8(self.image_paths[real_idx])

        if self.is_train:
            clean_hr = _random_crop_and_augment_tensor(img_u8, self.hr_grid_size)
            degraded_lr = apply_dsp_degradation(clean_hr, scale=self.scale)
        else:
            clean_hr = _center_crop_tensor(img_u8, self.hr_grid_size)
            degraded_lr = apply_dsp_degradation(clean_hr, scale=self.scale, seed=2000 + real_idx)

        return degraded_lr, clean_hr


class DIV2KFullValDataset(Dataset):
    """Yields full-resolution (degraded_lr [H/4, W/4], clean_hr [H, W]) pairs for 4x SR evaluation."""
    def __init__(self, hr_dir: str, scale: int = Config.SR_SCALE):
        self.image_paths = _list_images(hr_dir)
        self.scale = scale

    def __len__(self) -> int:
        return len(self.image_paths)

    def __getitem__(self, idx: int):
        path = self.image_paths[idx]
        with Image.open(path) as img:
            clean_hr = TF.to_tensor(img.convert("RGB"))
        # Ensure exact divisibility by SR_SCALE (4)
        _, h, w = clean_hr.shape
        h_crop = (h // self.scale) * self.scale
        w_crop = (w // self.scale) * self.scale
        clean_hr = clean_hr[:, :h_crop, :w_crop]

        degraded_lr = apply_dsp_degradation(clean_hr, scale=self.scale, seed=3000 + idx)
        return degraded_lr, clean_hr, os.path.basename(path)