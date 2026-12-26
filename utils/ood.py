"""Out-of-distribution (OOD) benchmark suites and checkpoint evaluation.

Provides deterministic, zero-download evaluation suites that test whether a
trained reconstruction model generalizes beyond the 50 synthetic glyphs and
shapes generated in ``utils/dataset.py``:

- ``unseen_fonts``: uppercase, lowercase, digits, and symbols rendered in
  serif/monospace/oblique fonts that are not used during synthetic training.
- ``natural_grayscale``: real camera, document, medical-phantom, and texture
  images bundled with ``scikit-image`` (``skimage.data``).
- ``external_dir``: user-supplied folder of grayscale/RGB images (for example,
  exported MNIST or Fashion-MNIST samples).
"""

from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from skimage import data as skimage_data
import torch

from utils.evaluation import report, score
from utils.speckle_physics import generate_training_pair

TRAINING_FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"

UNSEEN_FONT_CANDIDATES = (
    "/usr/share/fonts/truetype/dejavu/DejaVuSerif-Bold.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
    "/usr/share/fonts/truetype/freefont/FreeMonoOblique.ttf",
    "/usr/share/fonts/truetype/freefont/FreeMonoBold.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSerif.ttf",
    "/usr/share/fonts/truetype/freefont/FreeMono.ttf",
)

UNSEEN_GLYPHS = list("ABEGHKMNQRSXaegmnr358@&#")

NATURAL_IMAGE_NAMES = (
    "camera",
    "coins",
    "moon",
    "clock",
    "astronaut",
    "text",
    "page",
    "brick",
    "grass",
    "gravel",
    "shepp_logan_phantom",
    "checkerboard",
    "horse",
)

VALID_IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".tif"}


def _resize_to_unit_float(arr: np.ndarray, image_size: int) -> np.ndarray:
    """Convert a 2D or 3D image array into float32 grayscale in [0, 1]."""
    arr = np.asarray(arr)
    if arr.dtype == np.bool_:
        gray = arr.astype(np.float32)
    elif arr.ndim == 3:
        # Standard luminance weights for RGB inputs such as astronaut
        gray = (
            0.299 * arr[..., 0].astype(np.float32)
            + 0.587 * arr[..., 1].astype(np.float32)
            + 0.114 * arr[..., 2].astype(np.float32)
        )
        if arr.dtype == np.uint8:
            gray /= 255.0
    elif arr.dtype == np.uint8:
        gray = arr.astype(np.float32) / 255.0
    else:
        gray = arr.astype(np.float32)

    if not np.isfinite(gray).all():
        raise ValueError("Image contains non-finite values")
    gmin, gmax = float(gray.min()), float(gray.max())
    if gmin < 0.0 or gmax > 1.0:
        gray = (gray - gmin) / (gmax - gmin) if gmax > gmin else np.zeros_like(gray)

    uint8 = np.clip(np.round(gray * 255.0), 0, 255).astype(np.uint8)
    pil = Image.fromarray(uint8).resize((image_size, image_size), Image.BILINEAR)
    return np.asarray(pil, dtype=np.float32) / 255.0


def build_unseen_fonts_suite(
    image_size: int,
    glyphs: Sequence[str] = UNSEEN_GLYPHS,
    font_paths: Optional[Sequence[str]] = None,
) -> Tuple[List[np.ndarray], List[str]]:
    """Render glyphs across fonts distinct from the training font."""
    candidates = font_paths if font_paths is not None else UNSEEN_FONT_CANDIDATES
    available = [p for p in candidates if Path(p).is_file() and p != TRAINING_FONT]
    if not available:
        available = ["__default__"]

    images: List[np.ndarray] = []
    names: List[str] = []
    for idx, ch in enumerate(glyphs):
        font_path = available[idx % len(available)]
        img = Image.new("L", (image_size, image_size), 0)
        draw = ImageDraw.Draw(img)
        if font_path == "__default__":
            font = ImageFont.load_default()
            font_label = "default"
        else:
            font = ImageFont.truetype(font_path, size=int(image_size * 0.65))
            font_label = Path(font_path).stem

        bbox = draw.textbbox((0, 0), ch, font=font)
        tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
        x = (image_size - tw) // 2 - bbox[0]
        y = (image_size - th) // 2 - bbox[1]
        draw.text((x, y), ch, fill=255, font=font)

        arr = np.asarray(img, dtype=np.float32) / 255.0
        images.append(arr)
        names.append(f"{font_label}:{ch}")

    return images, names


def build_natural_grayscale_suite(
    image_size: int,
    image_names: Sequence[str] = NATURAL_IMAGE_NAMES,
) -> Tuple[List[np.ndarray], List[str]]:
    """Load real grayscale, document, phantom, and texture images from skimage."""
    images: List[np.ndarray] = []
    names: List[str] = []
    for name in image_names:
        loader = getattr(skimage_data, name, None)
        if loader is None:
            continue
        raw = loader()
        images.append(_resize_to_unit_float(raw, image_size))
        names.append(name)
    if not images:
        raise ValueError("No skimage.data images could be loaded")
    return images, names


def load_external_image_suite(
    image_dir: str,
    image_size: int,
    max_images: Optional[int] = None,
) -> Tuple[List[np.ndarray], List[str]]:
    """Load grayscale images from an external directory (e.g., MNIST/Fashion-MNIST)."""
    root = Path(image_dir)
    if not root.is_dir():
        raise FileNotFoundError(f"OOD image directory not found: {image_dir}")

    paths = sorted(
        p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in VALID_IMAGE_EXTS
    )
    if max_images is not None:
        paths = paths[:max_images]
    if not paths:
        raise ValueError(f"No valid images found under: {image_dir}")

    images: List[np.ndarray] = []
    names: List[str] = []
    for path in paths:
        with Image.open(path) as opened:
            gray = opened.convert("L").resize((image_size, image_size), Image.BILINEAR)
            arr = np.asarray(gray, dtype=np.float32) / 255.0
        images.append(arr)
        names.append(str(path.relative_to(root)))
    return images, names


def build_default_ood_suites(
    image_size: int,
    external_dir: Optional[str] = None,
    max_external_images: Optional[int] = None,
) -> Dict[str, Tuple[List[np.ndarray], List[str]]]:
    """Assemble the default OOD evaluation suites for a target resolution."""
    suites: Dict[str, Tuple[List[np.ndarray], List[str]]] = {
        "unseen_fonts": build_unseen_fonts_suite(image_size),
        "natural_grayscale": build_natural_grayscale_suite(image_size),
    }
    if external_dir:
        suites["external_dir"] = load_external_image_suite(
            external_dir, image_size, max_images=max_external_images
        )
    return suites


def evaluate_ood_suite(
    model: torch.nn.Module,
    images: Sequence[np.ndarray],
    names: Sequence[str],
    image_size: int,
    output_dir: str,
    suite_name: str,
    seed: int = 42,
    samples_per_image: int = 1,
    device: str = "cpu",
    num_shifts_range: Tuple[int, int] = (2, 5),
    shift_pixels_range: Tuple[int, int] = (1, 4),
    batch_size: int = 4,
) -> Dict:
    """Evaluate a model checkpoint deterministically on one OOD image suite."""
    if len(images) != len(names):
        raise ValueError("images and names must have the same length")
    if samples_per_image < 1:
        raise ValueError("samples_per_image must be >= 1")

    # Deterministic scattering conditions decoupled from global numpy RNG
    autocorrs: List[np.ndarray] = []
    targets: List[np.ndarray] = []
    meta: List[Tuple[str, int, int, int]] = []
    sample_idx = 0
    for img, name in zip(images, names, strict=True):
        for repeat in range(samples_per_image):
            rng = np.random.default_rng((seed, 99, sample_idx))
            num_shifts = int(rng.integers(*num_shifts_range))
            shift_pixels = int(rng.integers(*shift_pixels_range))
            key_seed = int(rng.integers(0, 2**31))
            ac, gt = generate_training_pair(
                img,
                key_seed=key_seed,
                num_shifts=num_shifts,
                shift_pixels=shift_pixels,
                target_size=image_size,
            )
            autocorrs.append(ac)
            targets.append(gt)
            meta.append((name, repeat, key_seed, num_shifts))
            sample_idx += 1

    model.eval()
    rows: List[Dict] = []
    dev = torch.device(device)
    with torch.inference_mode():
        for start in range(0, len(autocorrs), batch_size):
            end = min(start + batch_size, len(autocorrs))
            xb = torch.from_numpy(np.stack(autocorrs[start:end])).unsqueeze(1).to(dev)
            preds = model(xb).cpu().numpy()[:, 0]
            for offset, pred in enumerate(preds):
                idx = start + offset
                name, repeat, key_seed, num_shifts = meta[idx]
                metrics = score(targets[idx], np.clip(pred, 0.0, 1.0))
                rows.append(
                    {
                        "sample": idx,
                        "name": name,
                        "repeat": repeat,
                        "key_seed": key_seed,
                        "num_shifts": num_shifts,
                        **metrics,
                    }
                )

    return report(
        rows,
        output_dir,
        suite=suite_name,
        origin="ood_simulation",
        image_size=image_size,
        sources=len(images),
        samples_per_image=samples_per_image,
        seed=seed,
    )
