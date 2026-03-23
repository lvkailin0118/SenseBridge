from logger import logger

import os
import pathlib
import re
import time

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader
from torch.utils.data.dataset import Dataset
from torchvision import transforms
import librosa

CURRENT_DIRECTORY = pathlib.Path(__file__).parent.resolve()
def _resolve_dataset_directory() -> str:
    env_dir = os.environ.get("VAT_CMR_DATASET_DIR")
    if env_dir:
        return str(pathlib.Path(env_dir).expanduser().resolve())

    candidates = [
        CURRENT_DIRECTORY / "data",          # repo default: ./data
        CURRENT_DIRECTORY.parent / "data",   # legacy path: ../data
    ]
    for candidate in candidates:
        if candidate.is_dir():
            return str(candidate.resolve())

    raise FileNotFoundError(
        "Dataset directory not found. Put data in `data/` or `../data/`, "
        "or set the environment variable `VAT_CMR_DATASET_DIR` to the dataset root directory."
    )

DATASET_DIRECTORY = _resolve_dataset_directory()

OBJECT_NUMBERS = [1, 2, 3, 4, 13, 17, 18, 25, 29, 30, 33, 49, 50, 66, 67, 68, 71, 83, 89, 100]

TARGET_IMAGE_SIZE = (246, 246)
TARGET_AUDIO_LENGTH = 132300


def _default_image_transform():
    normalize = transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    return transforms.Compose([transforms.Resize(TARGET_IMAGE_SIZE), transforms.ToTensor(), normalize])


def _digits_in_name(name: str):
    m = re.findall(r"\d+", str(name))
    return int(m[0]) if m else None


def _env_flag(name: str, default: bool = False) -> bool:
    v = os.environ.get(name)
    if v is None:
        return bool(default)
    s = str(v).strip().lower()
    if s in {"1", "true", "t", "yes", "y", "on"}:
        return True
    if s in {"0", "false", "f", "no", "n", "off"}:
        return False
    return bool(default)


def _list_files(folder_dir: str, suffix: str):
    files = [
        os.path.join(folder_dir, f)
        for f in os.listdir(folder_dir)
        if str(f).lower().endswith(suffix)
    ]

    # Keep legacy behavior by default: do not sort (use filesystem order) to remain comparable to older results.
    # To enforce determinism / numeric alignment, set VAT_CMR_SORT_FILES=1.
    if not _env_flag("VAT_CMR_SORT_FILES", default=False):
        return files

    def _key(path: str):
        base = os.path.basename(path)
        d = _digits_in_name(os.path.splitext(base)[0])
        return (d if d is not None else 10**18, base)

    files.sort(key=_key)
    return files


class LazyMultiModalDataset(Dataset):
    """
    Lazy-loading tri-modal Dataset:
    - __init__ only builds a path index (fast)
    - __getitem__ loads wav/png on demand and applies transforms (DataLoader workers become effective)
    """

    def __init__(self, split: str, transform=None):
        super().__init__()
        split = str(split).strip().lower()
        if split not in {"train", "val", "test"}:
            raise ValueError(f"Invalid split={split!r}, expected one of: train|val|test")

        self.split = split
        self.transform = transform or _default_image_transform()
        self.label_to_idx = {obj: i for i, obj in enumerate(OBJECT_NUMBERS)}

        self.samples = []
        self._build_index()

    def _build_index(self):
        t0 = time.time()
        for object_number in OBJECT_NUMBERS:
            audio_dir = os.path.join(DATASET_DIRECTORY, "audio", self.split, str(object_number))
            touch_dir = os.path.join(DATASET_DIRECTORY, "touch", self.split, str(object_number))
            vision_dir = os.path.join(DATASET_DIRECTORY, "vision", self.split, str(object_number))

            for d in (audio_dir, touch_dir, vision_dir):
                if not os.path.isdir(d):
                    raise FileNotFoundError(f"Missing data directory: {d}")

            audio_files = _list_files(audio_dir, ".wav")
            touch_files = _list_files(touch_dir, ".png")
            vision_files = _list_files(vision_dir, ".png")

            n = min(len(audio_files), len(touch_files), len(vision_files))
            if n == 0:
                raise FileNotFoundError(
                    f"split={self.split} object={object_number} has at least one empty modality: "
                    f"audio={len(audio_files)} touch={len(touch_files)} vision={len(vision_files)}"
                )

            if not (len(audio_files) == len(touch_files) == len(vision_files)):
                logger.log(
                    f"[WARN] split={self.split} object={object_number} modality counts mismatch: "
                    f"audio={len(audio_files)} touch={len(touch_files)} vision={len(vision_files)}; "
                    f"aligning by truncating to min n={n}."
                )

            label_idx = int(self.label_to_idx[object_number])
            for i in range(n):
                self.samples.append((audio_files[i], touch_files[i], vision_files[i], label_idx))

        elapsed = time.time() - t0
        logger.log(
            f"LazyMultiModalDataset(split={self.split}) index built: samples={len(self.samples)} "
            f"objects={len(OBJECT_NUMBERS)} time={elapsed:.2f}s"
        )

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        audio_path, touch_path, vision_path, label = self.samples[index]

        audio, _ = librosa.load(audio_path, sr=None)
        if len(audio) != TARGET_AUDIO_LENGTH:
            if len(audio) > TARGET_AUDIO_LENGTH:
                audio = audio[:TARGET_AUDIO_LENGTH]
            else:
                audio = np.pad(audio, (0, TARGET_AUDIO_LENGTH - len(audio)), mode="constant")
        audio_tensor = torch.from_numpy(audio).float().unsqueeze(0)

        with Image.open(touch_path) as img:
            tactile_tensor = self.transform(img.convert("RGB"))
        with Image.open(vision_path) as img:
            visual_tensor = self.transform(img.convert("RGB"))

        return audio_tensor, tactile_tensor, visual_tensor, label


def _resolve_num_workers(num_workers):
    if num_workers is not None:
        return int(num_workers)
    try:
        return int(os.environ.get("VAT_CMR_NUM_WORKERS", "8"))
    except Exception:
        return 8


def get_loader(batch_size, num_workers=None):
    """
    Returns:
      {'train': train_loader, 'test': val_loader}
    Note: the original code names the validation split as 'test'; kept for backward compatibility.
    """
    logger.log("Start building the train and validation dataset (lazy).")

    num_workers = _resolve_num_workers(num_workers)
    pin_memory = bool(torch.cuda.is_available())
    logger.log(f"DataLoader settings: batch_size={batch_size}, num_workers={num_workers}, pin_memory={pin_memory}")

    train_dataset = LazyMultiModalDataset(split="train")
    val_dataset = LazyMultiModalDataset(split="val")

    logger.log(f"Training on {len(OBJECT_NUMBERS)} objects.")
    logger.log(f"Train samples: {len(train_dataset)}; Validation samples: {len(val_dataset)}")

    kwargs_common = dict(batch_size=batch_size, num_workers=num_workers, pin_memory=pin_memory)
    if num_workers > 0:
        kwargs_common.update(dict(persistent_workers=True, prefetch_factor=2))

    train_loader = DataLoader(train_dataset, shuffle=True, **kwargs_common)
    val_loader = DataLoader(val_dataset, shuffle=False, **kwargs_common)
    return {"train": train_loader, "test": val_loader}


def get_test_loader(batch_size, num_workers=None):
    logger.log("Start building the test dataset (lazy).")

    num_workers = _resolve_num_workers(num_workers)
    pin_memory = bool(torch.cuda.is_available())
    logger.log(f"DataLoader settings: batch_size={batch_size}, num_workers={num_workers}, pin_memory={pin_memory}")

    test_dataset = LazyMultiModalDataset(split="test")
    logger.log(f"Test samples: {len(test_dataset)}")

    kwargs = dict(batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=pin_memory)
    if num_workers > 0:
        kwargs.update(dict(persistent_workers=True, prefetch_factor=2))
    test_loader = DataLoader(test_dataset, **kwargs)
    return {"test": test_loader}
