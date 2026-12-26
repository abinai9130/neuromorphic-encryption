"""
Neuromorphic Encryption Demo
==============================
End-to-end demonstration:
  1. Encrypt an input image (simulated speckle + events + autocorrelation)
  2. Decrypt using trained U-Net
  3. Verify if the decrypted image matches the original
  4. Visualize the full pipeline

Usage:
    python demo.py --image path/to/image.png --model checkpoints/best_model.pth
    python demo.py  # Uses default test image
"""

import os
import argparse
import numpy as np
from PIL import Image
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from models.unet import UNet
from utils.speckle_physics import encrypt_image
from utils.evaluation import pcc, score
from utils.checkpoint import load_checkpoint


def load_image(path: str, size: int = 128) -> np.ndarray:
    """Load and preprocess an image."""
    with Image.open(path) as opened:
        img = opened.convert('L').resize((size, size), Image.BILINEAR)
    return np.array(img).astype(np.float64) / 255.0


def create_test_image(size: int = 128, content: str = 'N') -> np.ndarray:
    """Create a test image (letter on black background)."""
    from PIL import ImageDraw, ImageFont
    img = Image.new('L', (size, size), 0)
    draw = ImageDraw.Draw(img)
    try:
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 
                                  size=int(size * 0.7))
    except OSError:
        font = ImageFont.load_default()
    
    bbox = draw.textbbox((0, 0), content, font=font)
    tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
    x = (size - tw) // 2
    y = (size - th) // 2 - bbox[1]
    draw.text((x, y), content, fill=255, font=font)
    return np.array(img).astype(np.float64) / 255.0


def decrypt_image(model, autocorrelation: np.ndarray, device: torch.device) -> np.ndarray:
    """Decrypt an autocorrelation image using the trained U-Net."""
    model.eval()
    with torch.no_grad():
        # Prepare input
        inp = torch.from_numpy(autocorrelation.astype(np.float32)).unsqueeze(0).unsqueeze(0)
        inp = inp.to(device)
        
        # Forward pass
        output = model(inp)
        
        # Convert back to numpy
        decrypted = output[0, 0].cpu().numpy()
    
    return decrypted


def run_full_pipeline(image: np.ndarray, model, device, key_seed: int = 42,
                      save_dir: str = 'outputs'):
    """Run the complete encrypt → decrypt → verify pipeline."""
    
    print("\n" + "=" * 60)
    print("NEUROMORPHIC ENCRYPTION PIPELINE")
    print("=" * 60)
    
    # === ENCRYPTION ===
    print("\n[1] ENCRYPTING IMAGE...")
    autocorr, intermediates = encrypt_image(
        image, key_seed=key_seed, num_shifts=3, shift_pixels=2
    )
    print(f"    Scattering seed: {key_seed}")
    print(f"    Speckle pattern shape: {intermediates['speckle'].shape}")
    print(f"    Accumulated events shape: {intermediates['accumulated_events'].shape}")
    print(f"    Autocorrelation shape: {autocorr.shape}")
    
    # === DECRYPTION ===
    print("\n[2] DECRYPTING WITH U-NET...")
    decrypted = decrypt_image(model, autocorr, device)
    print(f"    Decrypted image shape: {decrypted.shape}")
    
    print("\n[3] RECONSTRUCTION QUALITY...")
    metrics = score(image, decrypted)
    correlation = metrics["pcc"]
    print(f"    PSNR:  {metrics['psnr_db']:.2f} dB")
    print(f"    SSIM:  {metrics['ssim']:.4f}")
    print(f"    PCC:   {correlation:.4f}")

    print("\n[4] REPEATING SIMULATION WITH ANOTHER SCATTERING SEED...")
    alternate, _ = encrypt_image(image, key_seed=key_seed + 12345,
                                 num_shifts=3, shift_pixels=2)
    alternate_dec = decrypt_image(model, alternate, device)
    alternate_corr = pcc(image, alternate_dec)
    print(f"    Alternate seed PCC: {alternate_corr:.4f}")
    print("    (Note: run evaluate_security.py for multi-seed key-sensitivity and crypto metrics.)")

    # === VISUALIZATION ===
    print("\n[5] GENERATING VISUALIZATION...")
    
    fig = plt.figure(figsize=(18, 10))
    
    # Row 1: Full pipeline
    ax1 = fig.add_subplot(2, 4, 1)
    ax1.imshow(image, cmap='gray', vmin=0, vmax=1)
    ax1.set_title('1. Original\n(Plaintext)', fontsize=11, fontweight='bold')
    ax1.axis('off')
    
    ax2 = fig.add_subplot(2, 4, 2)
    speckle_vis = np.log1p(intermediates['speckle'])
    ax2.imshow(speckle_vis, cmap='hot')
    ax2.set_title('2. Speckle Pattern\n(Coherent Scattering)', fontsize=11)
    ax2.axis('off')
    
    ax3 = fig.add_subplot(2, 4, 3)
    ax3.imshow(intermediates['accumulated_events'], cmap='RdBu_r')
    ax3.set_title('3. Accumulated Events\n(Event Camera Sim)', fontsize=11)
    ax3.axis('off')
    
    ax4 = fig.add_subplot(2, 4, 4)
    ax4.imshow(autocorr, cmap='hot')
    ax4.set_title('4. Autocorrelation\n(Encrypted Ciphertext)', fontsize=11)
    ax4.axis('off')
    
    # Row 2: Decryption results
    ax5 = fig.add_subplot(2, 4, 5)
    ax5.imshow(autocorr, cmap='hot')
    ax5.set_title('5. Input to U-Net\n(Autocorrelation)', fontsize=11)
    ax5.axis('off')
    
    ax6 = fig.add_subplot(2, 4, 6)
    ax6.imshow(decrypted, cmap='gray', vmin=0, vmax=1)
    ax6.set_title(f'6. Reconstruction (First Seed)\nPCC={correlation:.3f}',
                  fontsize=11, fontweight='bold')
    ax6.axis('off')
    
    ax7 = fig.add_subplot(2, 4, 7)
    ax7.imshow(alternate_dec, cmap='gray', vmin=0, vmax=1)
    ax7.set_title(f'7. Reconstruction (Second Seed)\nPCC={alternate_corr:.3f}',
                  fontsize=11)
    ax7.axis('off')
    
    ax8 = fig.add_subplot(2, 4, 8)
    ax8.imshow(image, cmap='gray', vmin=0, vmax=1)
    ax8.set_title('8. Ground Truth\n(Original)', fontsize=11)
    ax8.axis('off')
    
    plt.suptitle("Simulated event imaging and U-Net reconstruction",
                 fontsize=14, fontweight="bold", y=1.02)
    plt.tight_layout()
    
    save_path = os.path.join(save_dir, 'full_pipeline_demo.png')
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"    Saved to: {save_path}")
    
    # === ROBUSTNESS TEST ===
    print("\n[6] ROBUSTNESS TEST (Noise & Masking)...")
    
    fig, axes = plt.subplots(2, 4, figsize=(16, 8))
    
    # Noise tests
    rng = np.random.default_rng(key_seed)
    noise_levels = [0.01, 0.05, 0.1, 0.2]
    for i, noise_std in enumerate(noise_levels):
        noisy_autocorr = autocorr + rng.normal(0, noise_std, autocorr.shape)
        noisy_autocorr = np.clip(noisy_autocorr, 0, 1)
        noisy_dec = decrypt_image(model, noisy_autocorr, device)
        noisy_pcc = pcc(image, noisy_dec)
        
        axes[0, i].imshow(noisy_dec, cmap='gray', vmin=0, vmax=1)
        axes[0, i].set_title(f'Noise σ={noise_std}\nPCC={noisy_pcc:.3f}', fontsize=10)
        axes[0, i].axis('off')
    
    # Masking tests
    crop_ratios = [1/16, 1/8, 1/4, 1/2]
    h, w = autocorr.shape
    for i, ratio in enumerate(crop_ratios):
        cropped = autocorr.copy()
        crop_h = int(h * ratio)
        crop_w = int(w * ratio)
        cropped[:crop_h, :crop_w] = 0  # Zero out a portion
        
        cropped_dec = decrypt_image(model, cropped, device)
        cropped_pcc = pcc(image, cropped_dec)
        
        axes[1, i].imshow(cropped_dec, cmap='gray', vmin=0, vmax=1)
        axes[1, i].set_title(f'Masked area {crop_h * crop_w / (h * w):.1%}\nPCC={cropped_pcc:.3f}', fontsize=10)
        axes[1, i].axis('off')
    
    axes[0, 0].set_ylabel('Gaussian Noise', fontsize=12, fontweight='bold')
    axes[1, 0].set_ylabel('Masking', fontsize=12, fontweight='bold')
    
    plt.suptitle('Robustness Test: Decryption under Noise & Masking', fontsize=14)
    plt.tight_layout()
    save_path = os.path.join(save_dir, 'robustness_test.png')
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"    Saved to: {save_path}")
    
    print("\n" + "=" * 60)
    print("PIPELINE COMPLETE")
    print("=" * 60)
    
    return {
        'psnr': metrics['psnr_db'],
        'ssim': metrics['ssim'],
        'correlation': correlation,
        'alternate_seed_correlation': alternate_corr,
    }


def main():
    parser = argparse.ArgumentParser(description='Neuromorphic Encryption Demo')
    parser.add_argument('--image', type=str, default=None,
                        help='Path to input image to encrypt/decrypt')
    parser.add_argument('--model', type=str, default='checkpoints/best_model.pth',
                        help='Path to trained model checkpoint')
    parser.add_argument('--image_size', type=int, default=128,
                        help='Image size (must match training)')
    parser.add_argument('--key', type=int, default=42,
                        help='Simulation scattering seed')
    parser.add_argument('--save_dir', type=str, default='outputs',
                        help='Output directory')
    parser.add_argument('--letter', type=str, default='N',
                        help='Letter for test image (if no --image given)')
    
    args = parser.parse_args()
    os.makedirs(args.save_dir, exist_ok=True)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")
    
    # Load model
    print(f"\nLoading model from: {args.model}")
    model = UNet(in_channels=1, out_channels=1, features=[32, 64, 128, 256])
    try:
        checkpoint = load_checkpoint(args.model, model, args.image_size)
    except ValueError as exc:
        parser.error(str(exc))
    image_size = checkpoint["image_size"]
    model.to(device).eval()
    print(f"Model loaded (trained for {checkpoint['epoch']+1} epochs, "
          f"val_loss: {checkpoint['val_loss']:.6f})")
    
    # Load or create test image
    if args.image:
        print(f"\nLoading image: {args.image}")
        image = load_image(args.image, size=image_size)
    else:
        print(f"\nCreating test image: letter '{args.letter}'")
        image = create_test_image(size=image_size, content=args.letter)
    
    # Run full pipeline
    results = run_full_pipeline(image, model, device, key_seed=args.key, 
                                save_dir=args.save_dir)
    
    return results


if __name__ == '__main__':
    main()
