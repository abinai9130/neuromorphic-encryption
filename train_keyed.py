"""Train a FiLM key-conditioned U-Net (KeyedUNet) with wrong-key collapse loss.

Upgrades the keyless baseline U-Net to a 256-bit key-conditioned decoder:
  - Right 256-bit key ``k_true`` reconstructs the plaintext from autocorrelation.
  - Wrong 256-bit keys (50% single-bit flips of ``k_true``, 50% random keys) are
    explicitly supervised to collapse to uncorrelated pseudo-random output.
  - Uses full 256-bit ``HMAC-SHA256`` + PCG64 phase masks instead of legacy
    32-bit ``numpy.random.RandomState`` seeds.

Important security caveat:
    FiLM conditioning enforces behavioral key dependence inside this trained
    decoder, NOT information-theoretic confidentiality if an adversary already
    possesses the raw unencrypted autocorrelation and trains a separate keyless
    model. Pair with ``utils.crypto.encrypt_autocorrelation`` (256-bit AEAD)
    for cryptographic confidentiality and tamper detection.

Usage:
    python train_keyed.py --image_size 32 --epochs 20 --samples_per_image 2
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader

from models.unet import CombinedLoss, KeyedUNet
from utils.crypto import derive_key_bytes, derive_key_vector, flip_key_bit, generate_key
from utils.dataset import NeuromorphicEncryptionDataset
from utils.reproducibility import seed_training, split_manifest
from utils.speckle_physics import encrypt_image
from utils.training import save_atomic


def _batch_pcc(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    pf = pred.reshape(pred.size(0), -1)
    tf = target.reshape(target.size(0), -1)
    pc = pf - pf.mean(dim=1, keepdim=True)
    tc = tf - tf.mean(dim=1, keepdim=True)
    num = (pc * tc).sum(dim=1)
    den = torch.sqrt((pc ** 2).sum(dim=1) + 1e-8) * torch.sqrt((tc ** 2).sum(dim=1) + 1e-8)
    return num / den


def _sample_wrong_key_vectors(
    master_key: bytes,
    batch_size: int,
    key_dim: int,
    rng: np.random.Generator,
    device: torch.device,
) -> torch.Tensor:
    """Mix single-bit flips (hard negatives) and random 256-bit wrong keys."""
    vecs = []
    for i in range(batch_size):
        if i % 2 == 0:
            bit_idx = int(rng.integers(0, 256))
            wrong_key = flip_key_bit(master_key, bit_idx)
        else:
            wrong_key = rng.bytes(32)
            while wrong_key == master_key:
                wrong_key = rng.bytes(32)
        vecs.append(derive_key_vector(wrong_key, dim=key_dim))
    return torch.from_numpy(np.stack(vecs)).to(device)


def _encrypt_batch(gt_batch: torch.Tensor, master_key: bytes, seed_base: int) -> torch.Tensor:
    """Re-encrypt ground-truth images using 256-bit HMAC-SHA256 + PCG64 phase masks."""
    autocorrs = []
    for i in range(gt_batch.size(0)):
        img = gt_batch[i, 0].cpu().numpy().astype(np.float64)
        sample_key = hashlib.sha256(master_key + seed_base.to_bytes(8, "big") + i.to_bytes(4, "big")).digest()
        ac, _ = encrypt_image(img, key_bytes=sample_key, num_shifts=3, shift_pixels=2)
        autocorrs.append(ac.astype(np.float32))
    return torch.from_numpy(np.stack(autocorrs)).unsqueeze(1)


def _wrong_target_noise(gt_batch: torch.Tensor, seed: int) -> torch.Tensor:
    gen = torch.Generator(device="cpu").manual_seed(seed)
    return torch.rand(gt_batch.shape, generator=gen, dtype=gt_batch.dtype)


def train_epoch(
    model: KeyedUNet,
    loader: DataLoader,
    criterion: CombinedLoss,
    optimizer: torch.optim.Optimizer,
    master_key: bytes,
    true_vec_single: torch.Tensor,
    wrong_weight: float,
    rng: np.random.Generator,
    device: torch.device,
    epoch: int,
) -> dict[str, float]:
    model.train()
    pos_loss_sum = 0.0
    wrong_loss_sum = 0.0
    pos_pcc_sum = 0.0
    wrong_pcc_sum = 0.0
    total = 0

    for step, (_legacy_ac, gt) in enumerate(loader):
        # Use 256-bit keyed speckle forward model (full PCG64 entropy)
        autocorr = _encrypt_batch(gt, master_key, epoch * 10000 + step).to(device)
        gt = gt.to(device)
        bs = gt.size(0)
        true_vecs = true_vec_single.expand(bs, -1)
        wrong_vecs = _sample_wrong_key_vectors(master_key, bs, model.key_dim, rng, device)
        noise_target = _wrong_target_noise(gt.cpu(), epoch * 10000 + step + 777).to(device)

        optimizer.zero_grad()
        pred_true = model(autocorr, true_vecs)
        loss_pos = criterion(pred_true, gt)

        pred_wrong = model(autocorr, wrong_vecs)
        wrong_pcc = _batch_pcc(pred_wrong, gt)
        # Penalize correlation with plaintext and pull output toward high-entropy noise
        loss_wrong = (wrong_pcc ** 2).mean() + 0.5 * F.mse_loss(pred_wrong, noise_target)

        loss = loss_pos + wrong_weight * loss_wrong
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        pos_loss_sum += float(loss_pos.item()) * bs
        wrong_loss_sum += float(loss_wrong.item()) * bs
        pos_pcc_sum += float(_batch_pcc(pred_true.detach(), gt).mean().item()) * bs
        wrong_pcc_sum += float(wrong_pcc.detach().mean().item()) * bs
        total += bs

    n = max(total, 1)
    return {
        "train_pos_loss": pos_loss_sum / n,
        "train_wrong_loss": wrong_loss_sum / n,
        "train_pos_pcc": pos_pcc_sum / n,
        "train_wrong_pcc": wrong_pcc_sum / n,
    }


def eval_epoch(
    model: KeyedUNet,
    loader: DataLoader,
    criterion: CombinedLoss,
    master_key: bytes,
    true_vec_single: torch.Tensor,
    wrong_weight: float,
    device: torch.device,
) -> dict[str, float]:
    model.eval()
    pos_loss_sum = 0.0
    wrong_loss_sum = 0.0
    pos_pcc_sum = 0.0
    wrong_pcc_sum = 0.0
    total = 0

    with torch.inference_mode():
        for step, (_legacy_ac, gt) in enumerate(loader):
            autocorr = _encrypt_batch(gt, master_key, 900000 + step).to(device)
            gt = gt.to(device)
            bs = gt.size(0)
            true_vecs = true_vec_single.expand(bs, -1)
            # Fixed hard-negative 1-bit flips for deterministic validation
            wrong_vecs = torch.from_numpy(
                np.stack([derive_key_vector(flip_key_bit(master_key, (step * 8 + i) % 256), model.key_dim) for i in range(bs)])
            ).to(device)
            noise_target = _wrong_target_noise(gt.cpu(), 950000 + step).to(device)

            pred_true = model(autocorr, true_vecs)
            loss_pos = criterion(pred_true, gt)

            pred_wrong = model(autocorr, wrong_vecs)
            wrong_pcc = _batch_pcc(pred_wrong, gt)
            loss_wrong = (wrong_pcc ** 2).mean() + 0.5 * F.mse_loss(pred_wrong, noise_target)

            pos_loss_sum += float(loss_pos.item()) * bs
            wrong_loss_sum += float(loss_wrong.item()) * bs
            pos_pcc_sum += float(_batch_pcc(pred_true, gt).mean().item()) * bs
            wrong_pcc_sum += float(wrong_pcc.mean().item()) * bs
            total += bs

    n = max(total, 1)
    pos_pcc = pos_pcc_sum / n
    wrong_pcc = wrong_pcc_sum / n
    val_total = (pos_loss_sum + wrong_weight * wrong_loss_sum) / n
    return {
        "val_loss": val_total,
        "val_pos_loss": pos_loss_sum / n,
        "val_wrong_loss": wrong_loss_sum / n,
        "val_pos_pcc": pos_pcc,
        "val_wrong_pcc": wrong_pcc,
        "val_delta_pcc": pos_pcc - wrong_pcc,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Train a 256-bit FiLM key-conditioned U-Net")
    parser.add_argument("--image_size", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--samples_per_image", type=int, default=2)
    parser.add_argument("--key_dim", type=int, default=64)
    parser.add_argument("--key_embed_dim", type=int, default=128)
    parser.add_argument("--wrong_weight", type=float, default=1.5, help="Weight on wrong-key collapse loss")
    parser.add_argument("--secret_key", type=str, default="neuromorphic-research-demo-key",
                        help="Passphrase or key material hashed to 256-bit master key via SHA-256")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--save_dir", type=Path, default=Path("outputs/keyed"))
    parser.add_argument("--checkpoint_dir", type=Path, default=Path("checkpoints/keyed"))
    args = parser.parse_args()

    generator = seed_training(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    args.save_dir.mkdir(parents=True, exist_ok=True)
    args.checkpoint_dir.mkdir(parents=True, exist_ok=True)

    master_key = derive_key_bytes(args.secret_key)
    key_fingerprint = hashlib.sha256(master_key).hexdigest()[:16]
    true_vec_single = torch.from_numpy(derive_key_vector(master_key, dim=args.key_dim)).unsqueeze(0).to(device)
    rng = np.random.default_rng(args.seed + 2026)

    print(f"Device: {device} | KeyedUNet | key_bits=256 | key_sha256_prefix={key_fingerprint}")
    dataset = NeuromorphicEncryptionDataset(
        image_size=args.image_size,
        samples_per_image=args.samples_per_image,
        seed=args.seed,
        augment=True,
    )
    train_ds, val_ds, test_ds = dataset.split()
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, generator=generator)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False)

    model = KeyedUNet(
        in_channels=1,
        out_channels=1,
        features=[32, 64, 128, 256],
        key_dim=args.key_dim,
        key_embed_dim=args.key_embed_dim,
    ).to(device)
    print(f"Total parameters: {sum(p.numel() for p in model.parameters()):,}")

    criterion = CombinedLoss(npcc_weight=1.0, mse_weight=0.5)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=1e-5)
    scheduler = CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-6)

    config = {
        "trainer": "train_keyed.py",
        "model_type": "KeyedUNet",
        "image_size": args.image_size,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "lr": args.lr,
        "samples_per_image": args.samples_per_image,
        "key_bits": 256,
        "key_dim": args.key_dim,
        "key_embed_dim": args.key_embed_dim,
        "key_sha256_prefix": key_fingerprint,
        "wrong_weight": args.wrong_weight,
        "seed": args.seed,
        "device": str(device),
        "splits": split_manifest(train_ds, val_ds, test_ds),
    }
    (args.save_dir / "run_config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")

    best_val = float("inf")
    best_epoch = -1
    history = []

    for epoch in range(args.epochs):
        t0 = time.time()
        tr = train_epoch(
            model, train_loader, criterion, optimizer, master_key,
            true_vec_single, args.wrong_weight, rng, device, epoch,
        )
        va = eval_epoch(
            model, val_loader, criterion, master_key,
            true_vec_single, args.wrong_weight, device,
        )
        scheduler.step()
        elapsed = time.time() - t0
        row = {"epoch": epoch + 1, **tr, **va, "lr": scheduler.get_last_lr()[0], "seconds": elapsed}
        history.append(row)
        print(
            f"Ep {epoch+1:2d}/{args.epochs} | "
            f"ValLoss {va['val_loss']:+.4f} | "
            f"RightPCC {va['val_pos_pcc']:+.3f} | "
            f"1bitWrongPCC {va['val_wrong_pcc']:+.3f} | "
            f"ΔPCC {va['val_delta_pcc']:+.3f} | {elapsed:.1f}s"
        )
        if va["val_loss"] < best_val:
            best_val = va["val_loss"]
            best_epoch = epoch
            state = {
                "config": config,
                "model_type": "KeyedUNet",
                "key_dim": args.key_dim,
                "key_embed_dim": args.key_embed_dim,
                "epoch": epoch,
                "val_loss": float(best_val),
                "image_size": args.image_size,
                "model_state_dict": {k: v.detach().to("cpu", copy=True) for k, v in model.state_dict().items()},
            }
            save_atomic(args.checkpoint_dir / "best_model.pth", state)
        (args.save_dir / "history.json").write_text(json.dumps(history, indent=2) + "\n", encoding="utf-8")

    print(f"\nComplete! Best val_loss={best_val:.5f} at epoch {best_epoch + 1}")
    print(f"Checkpoint: {args.checkpoint_dir / 'best_model.pth'}")


if __name__ == "__main__":
    main()
