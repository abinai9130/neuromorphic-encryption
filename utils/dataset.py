"""
Dataset & Data Generation
==========================
Generates synthetic training data using the forward physics model.

The paper notes (Section 2.4):
"In order to reduce the cost of data collection, a synthetic framework
is proposed to generate the simulated data for DNN training."

"A total of nine groups of speckle events are generated, which have
distinct degraded processes with different scattering transport modes."
"""

from copy import copy
import hashlib
import os
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import torch
from torch.utils.data import Dataset
from utils.speckle_physics import generate_training_pair

# Real skimage.data sources strictly disjoint from utils.ood.NATURAL_IMAGE_NAMES
DISJOINT_NATURAL_TRAIN_SOURCES = (
    "chelsea",
    "coffee",
    "cell",
    "hubble_deep_field",
    "immunohistochemistry",
    "microaneurysms",
    "retina",
    "rocket",
    "colorwheel",
)


class NeuromorphicEncryptionDataset(Dataset):
    """
    On-the-fly synthetic dataset for training the decryption U-Net.

    For each sample, takes a ground truth image, applies the forward
    encryption model with random scattering conditions, and returns
    the (autocorrelation, ground_truth) pair.

    Supports:
    - Custom images from a folder
    - Auto-generated letter/shape images (if no custom images provided)
    - Multiple scattering conditions per image (data augmentation)
    """

    def __init__(self, image_dir: str = None, image_size: int = 256,
                 samples_per_image: int = 8, num_shifts_range=(2, 5),
                 shift_pixels_range=(1, 4), augment: bool = True,
                 images=None, seed=42, dataset_mode: str = "synthetic"):
        """
        Args:
            image_dir: Path to folder with custom images (jpg/png).
                       If None, generates synthetic (or mixed) images automatically.
            image_size: Target image size (default 256x256 per the paper).
            samples_per_image: Number of different scattering conditions per image.
            num_shifts_range: Range for number of motion shifts.
            shift_pixels_range: Range for shift amount in pixels.
            augment: Whether to apply random augmentations.
            images: Optional normalized source arrays instead of loading files.
            seed: Controls synthetic noise patterns.
            dataset_mode: ``"synthetic"`` (original 50 glyphs/shapes/noise) or
                          ``"mixed"`` (synthetic + leak-free natural crops +
                          procedural continuous-tone grayscale scenes).
        """
        if dataset_mode not in ("synthetic", "mixed"):
            raise ValueError(f"Unsupported dataset_mode: {dataset_mode!r}")
        self.image_size = image_size
        self.samples_per_image = samples_per_image
        self.num_shifts_range = num_shifts_range
        self.shift_pixels_range = shift_pixels_range
        self.augment = augment
        self.dataset_mode = dataset_mode

        self.seed = seed
        self.eval_seed = None
        if images is not None:
            self.images = list(images)
            return
        self.images = []

        if image_dir and os.path.exists(image_dir):
            # Load custom images
            valid_ext = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff'}
            for fname in sorted(os.listdir(image_dir)):
                if os.path.splitext(fname)[1].lower() in valid_ext:
                    path = os.path.join(image_dir, fname)
                    with Image.open(path) as opened:
                        img = opened.convert('L').resize((image_size, image_size), Image.BILINEAR)
                    arr = np.array(img).astype(np.float32) / 255.0
                    self.images.append(arr)

            if len(self.images) == 0:
                print(f"No images found in {image_dir}, generating {dataset_mode} images...")
                self.images = self._build_default_images()
        else:
            print(f"No image directory provided, generating {dataset_mode} images...")
            self.images = self._build_default_images()

        print(f"Dataset: {len(self.images)} base images × {samples_per_image} scattering conditions = {len(self)} samples")

    def _build_default_images(self):
        if self.dataset_mode == "mixed":
            return self._generate_mixed_images()
        return self._generate_synthetic_images()

    def _generate_synthetic_images(self, count=50):
        """Generate diverse synthetic images for training."""
        images = []
        size = self.image_size

        # Letters (similar to the paper's N, L, H, 3, 5, X targets)
        letters = list("ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789")
        for letter in letters:
            img = Image.new('L', (size, size), 0)
            draw = ImageDraw.Draw(img)
            # Use default font, scale text to fill image
            try:
                font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", size=int(size * 0.7))
            except OSError:
                font = ImageFont.load_default()

            bbox = draw.textbbox((0, 0), letter, font=font)
            tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
            x = (size - tw) // 2
            y = (size - th) // 2 - bbox[1]
            draw.text((x, y), letter, fill=255, font=font)
            arr = np.array(img).astype(np.float32) / 255.0
            images.append(arr)

        # Simple shapes
        shapes = ['circle', 'square', 'triangle', 'star', 'cross']
        for shape in shapes:
            img = Image.new('L', (size, size), 0)
            draw = ImageDraw.Draw(img)
            margin = size // 6

            if shape == 'circle':
                draw.ellipse([margin, margin, size - margin, size - margin], fill=255)
            elif shape == 'square':
                draw.rectangle([margin, margin, size - margin, size - margin], fill=255)
            elif shape == 'triangle':
                points = [(size // 2, margin), (margin, size - margin), (size - margin, size - margin)]
                draw.polygon(points, fill=255)
            elif shape == 'star':
                cx, cy, r = size // 2, size // 2, size // 3
                points = []
                for i in range(10):
                    angle = np.pi / 2 + i * np.pi / 5
                    rad = r if i % 2 == 0 else r // 2
                    points.append((int(cx + rad * np.cos(angle)), int(cy - rad * np.sin(angle))))
                draw.polygon(points, fill=255)
            elif shape == 'cross':
                t = size // 6
                draw.rectangle([size // 2 - t, margin, size // 2 + t, size - margin], fill=255)
                draw.rectangle([margin, size // 2 - t, size - margin, size // 2 + t], fill=255)

            arr = np.array(img).astype(np.float32) / 255.0
            images.append(arr)

        # Random noise patterns
        rng = np.random.default_rng(self.seed)
        for _ in range(9):
            arr = rng.random((size, size)).astype(np.float32)
            arr = (arr > 0.7).astype(np.float32)  # Binary random pattern
            images.append(arr)

        return images

    def _generate_mixed_images(self):
        """Build a leak-free mixed training set: synthetic + disjoint natural + procedural.

        Strictly excludes every image in ``utils.ood.NATURAL_IMAGE_NAMES`` and
        every unseen font in ``utils.ood.UNSEEN_FONT_CANDIDATES`` so OOD scores
        measure genuine cross-domain generalization without train/test leakage.
        """
        from skimage import data as skimage_data

        size = self.image_size
        images = list(self._generate_synthetic_images())

        # Real natural grayscale/RGB images strictly disjoint from utils.ood.NATURAL_IMAGE_NAMES
        rng = np.random.default_rng(self.seed + 31415)

        for name in DISJOINT_NATURAL_TRAIN_SOURCES:
            loader = getattr(skimage_data, name, None)
            if loader is None:
                continue
            raw = np.asarray(loader())
            if raw.dtype == np.bool_:
                gray = raw.astype(np.float32)
            elif raw.ndim == 3:
                gray = (
                    0.299 * raw[..., 0].astype(np.float32)
                    + 0.587 * raw[..., 1].astype(np.float32)
                    + 0.114 * raw[..., 2].astype(np.float32)
                )
                if raw.dtype == np.uint8:
                    gray /= 255.0
            elif raw.dtype == np.uint8:
                gray = raw.astype(np.float32) / 255.0
            else:
                gray = raw.astype(np.float32)

            lo, hi = float(gray.min()), float(gray.max())
            if hi > lo:
                gray = (gray - lo) / (hi - lo)
            else:
                continue

            h, w = gray.shape
            side = min(h, w)
            # Full center square crop + 3 distinct multi-scale sub-crops per source
            crops = [gray[(h - side) // 2:(h - side) // 2 + side, (w - side) // 2:(w - side) // 2 + side]]
            for _ in range(3):
                scale = float(rng.uniform(0.45, 0.85))
                ch = max(16, int(side * scale))
                y0 = int(rng.integers(0, max(1, h - ch + 1)))
                x0 = int(rng.integers(0, max(1, w - ch + 1)))
                crops.append(gray[y0:y0 + ch, x0:x0 + ch])

            for crop in crops:
                u8 = np.clip(np.round(crop * 255.0), 0, 255).astype(np.uint8)
                resized = Image.fromarray(u8).resize((size, size), Image.BILINEAR)
                images.append(np.asarray(resized, dtype=np.float32) / 255.0)

        # Procedural continuous-tone grayscale scenes (gradients, blobs, waves, layered shapes)
        yy, xx = np.mgrid[0:size, 0:size].astype(np.float32) / max(size - 1, 1)
        for i in range(30):
            bg_a = float(rng.uniform(0.0, 0.8))
            bg_b = float(rng.uniform(0.0, 0.8))
            theta = float(rng.uniform(0.0, 2.0 * np.pi))
            proj = (xx - 0.5) * np.cos(theta) + (yy - 0.5) * np.sin(theta) + 0.5
            canvas = bg_a * (1.0 - proj) + bg_b * proj

            # Add smooth sinusoidal texture on half of procedural scenes
            if i % 2 == 0:
                fx = float(rng.uniform(1.0, 5.0))
                fy = float(rng.uniform(1.0, 5.0))
                phase = float(rng.uniform(0.0, 2.0 * np.pi))
                amp = float(rng.uniform(0.08, 0.25))
                canvas += amp * np.sin(2.0 * np.pi * (fx * xx + fy * yy) + phase)

            # Layer 2-5 soft Gaussian blobs with mixed bright/dark polarity
            n_blobs = int(rng.integers(2, 6))
            for _ in range(n_blobs):
                cx = float(rng.uniform(0.15, 0.85))
                cy = float(rng.uniform(0.15, 0.85))
                sigma = float(rng.uniform(0.08, 0.26))
                sign = 1.0 if rng.random() > 0.4 else -1.0
                strength = float(rng.uniform(0.25, 0.75)) * sign
                dist2 = (xx - cx) ** 2 + (yy - cy) ** 2
                canvas += strength * np.exp(-dist2 / (2.0 * sigma * sigma))

            lo, hi = float(canvas.min()), float(canvas.max())
            if hi > lo:
                canvas = (canvas - lo) / (hi - lo)
            else:
                canvas = np.zeros_like(canvas)
            images.append(canvas.astype(np.float32))

        return images

    def split(self):
        """Partition sources before sampling, keeping exact duplicates together."""
        groups = {}
        for image in self.images:
            digest = hashlib.sha256(image.tobytes()).digest()
            groups.setdefault(digest, []).append(image)
        if len(groups) < 3:
            raise ValueError("Need at least three distinct source images for train/val/test")

        sources = list(groups.values())
        order = np.random.default_rng(self.seed).permutation(len(sources))
        held = max(1, round(len(sources) * 0.1))
        partitions = np.split(order, [len(order) - 2 * held, len(order) - held])
        datasets = []
        for role, indices in enumerate(partitions):
            subset = copy(self)
            subset.images = [image for i in indices for image in sources[i]]
            if role:
                subset.augment = False
                subset.eval_seed = (self.seed, role)
            datasets.append(subset)
        return tuple(datasets)

    def __len__(self):
        return len(self.images) * self.samples_per_image

    def __getitem__(self, idx):
        img_idx = idx // self.samples_per_image


        image = self.images[img_idx].copy()

        # Apply augmentation if enabled
        if self.augment:
            # Random rotation (0, 90, 180, 270)
            k = np.random.randint(0, 4)
            image = np.rot90(image, k).copy()

            # Random horizontal flip
            if np.random.random() > 0.5:
                image = np.fliplr(image).copy()

            if self.dataset_mode == "mixed":
                # Random vertical flip
                if np.random.random() > 0.5:
                    image = np.flipud(image).copy()
                # Subtle intensity/contrast jitter keeping pixels in [0, 1]
                # (No polarity inversion: autocorrelation discards contrast sign,
                #  so inverting creates contradictory labels for identical inputs.)
                gain = float(np.random.uniform(0.85, 1.15))
                bias = float(np.random.uniform(-0.08, 0.08))
                image = np.clip(image * gain + bias, 0.0, 1.0).astype(np.float32)

        # Random scattering parameters (different conditions per paper)
        if self.eval_seed is None:
            randint = np.random.randint
        else:
            randint = np.random.default_rng((*self.eval_seed, idx)).integers
        num_shifts = int(randint(*self.num_shifts_range))
        shift_pixels = int(randint(*self.shift_pixels_range))

        # Generate encrypted autocorrelation
        autocorr, ground_truth = generate_training_pair(
            image,
            key_seed=int(randint(0, 2**31)),
            num_shifts=num_shifts,
            shift_pixels=shift_pixels,
            target_size=self.image_size
        )

        # Convert to tensors (add channel dimension)
        autocorr_tensor = torch.from_numpy(autocorr).unsqueeze(0)  # (1, H, W)
        gt_tensor = torch.from_numpy(ground_truth).unsqueeze(0)     # (1, H, W)

        return autocorr_tensor, gt_tensor
