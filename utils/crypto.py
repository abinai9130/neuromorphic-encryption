"""256-bit key derivation, neural conditioning vectors, and AEAD wrapping.

Provides standard-library cryptographic primitives (zero extra dependencies)
for upgrading the simulation beyond 32-bit ``numpy.random.RandomState`` seeds:

1. **Key generation & derivation (256-bit):**
   ``generate_key()`` draws 32 cryptographically random bytes via ``secrets``.
   ``derive_key_bytes(material)`` normalizes passphrases, hex keys, or integers
   to a 32-byte key via SHA-256 with explicit domain separation.
2. **Full-entropy phase RNG:**
   ``phase_rng_from_key(key)`` seeds NumPy's PCG64 generator with a full 256-bit
   ``HMAC-SHA256`` digest (unlike legacy 32-bit ``RandomState`` seeds).
3. **FiLM conditioning vector:**
   ``derive_key_vector(key, dim)`` expands a 256-bit key deterministically into
   a zero-mean, unit-variance-scaled ``float32`` vector in ``HMAC-SHA256``
   counter mode so even a 1-bit key change produces an uncorrelated embedding.
4. **Authenticated Encryption (Encrypt-then-MAC):**
   ``encrypt_autocorrelation(arr, key)`` and ``decrypt_autocorrelation(pkg, key)``
   wrap serialized autocorrelation tensors using an ``HMAC-SHA256`` CTR-style
   keystream with a fresh 128-bit random nonce and a 256-bit ``HMAC-SHA256``
   authentication tag. Any wrong key or 1-bit modification is rejected.
   (Note: this uses standard-library HMAC-SHA256 for zero-dependency research
   portability; for production deployments prefer AES-256-GCM or
   ChaCha20-Poly1305 from a vetted library such as ``cryptography``.)
"""
from __future__ import annotations

import hashlib
import hmac
import secrets
import struct
from typing import Union

import numpy as np

KEY_BYTES = 32   # 256-bit key
NONCE_BYTES = 16 # 128-bit random nonce
TAG_BYTES = 32   # 256-bit HMAC-SHA256 tag
KeyMaterial = Union[bytes, bytearray, str, int]


def generate_key() -> bytes:
    """Return a fresh cryptographically secure 256-bit key (32 bytes)."""
    return secrets.token_bytes(KEY_BYTES)


def derive_key_bytes(key: KeyMaterial, domain: str = "neuromorphic-key-v1") -> bytes:
    """Normalize key material to a 32-byte (256-bit) key.

    Raw 32-byte inputs are used directly; other byte strings, strings, or
    non-negative integers are hashed with SHA-256 under a domain prefix.
    """
    if isinstance(key, (bytes, bytearray)):
        raw = bytes(key)
        if len(raw) == KEY_BYTES:
            return raw
        payload = raw
    elif isinstance(key, str):
        payload = key.encode("utf-8")
    elif isinstance(key, int) and not isinstance(key, bool):
        if key < 0:
            raise ValueError("Integer key material must be non-negative")
        length = max(1, (key.bit_length() + 7) // 8)
        payload = key.to_bytes(length, "big")
    else:
        raise TypeError(f"Unsupported key material type: {type(key).__name__}")

    return hashlib.sha256(domain.encode("utf-8") + b"\x00" + payload).digest()


def flip_key_bit(key: bytes, bit_index: int = 0) -> bytes:
    """Return a copy of a 32-byte key with one bit flipped (hard negative test)."""
    k = derive_key_bytes(key)
    if not 0 <= bit_index < len(k) * 8:
        raise ValueError(f"bit_index must be in [0, {len(k) * 8 - 1}]")
    buf = bytearray(k)
    byte_idx, bit_pos = divmod(bit_index, 8)
    buf[byte_idx] ^= 1 << bit_pos
    return bytes(buf)


def phase_rng_from_key(key: KeyMaterial, domain: str = "phase-mask-v1") -> np.random.Generator:
    """Seed NumPy PCG64 with a full 256-bit HMAC-SHA256 digest."""
    master = derive_key_bytes(key)
    digest = hmac.new(master, domain.encode("utf-8"), hashlib.sha256).digest()
    seed_int = int.from_bytes(digest, "big")
    return np.random.default_rng(seed_int)


def derive_key_vector(key: KeyMaterial, dim: int = 64, domain: str = "film-embed-v1") -> np.ndarray:
    """Derive a deterministic float32 conditioning vector in [-1, 1] from a 256-bit key."""
    if dim < 1:
        raise ValueError("Conditioning vector dimension must be >= 1")
    master = derive_key_bytes(key)
    out = bytearray()
    counter = 0
    # 4 bytes per uint32 element mapped uniformly to [-1, 1]
    needed = dim * 4
    while len(out) < needed:
        msg = domain.encode("utf-8") + b"\x00" + struct.pack(">Q", counter)
        out.extend(hmac.new(master, msg, hashlib.sha256).digest())
        counter += 1
    u32 = np.frombuffer(bytes(out[:needed]), dtype=">u4").astype(np.float64)
    vec = (u32 / float(2**32 - 1)) * 2.0 - 1.0
    return vec.astype(np.float32)


def _hmac_keystream(enc_key: bytes, nonce: bytes, length: int) -> bytes:
    """Generate a pseudorandom byte stream using HMAC-SHA256 in counter mode."""
    stream = bytearray()
    counter = 0
    while len(stream) < length:
        block = hmac.new(enc_key, nonce + struct.pack(">Q", counter), hashlib.sha256).digest()
        stream.extend(block)
        counter += 1
    return bytes(stream[:length])


def _split_subkeys(master_key: bytes) -> tuple[bytes, bytes]:
    enc_key = hmac.new(master_key, b"aead-enc-subkey-v1", hashlib.sha256).digest()
    mac_key = hmac.new(master_key, b"aead-mac-subkey-v1", hashlib.sha256).digest()
    return enc_key, mac_key


def encrypt_autocorrelation(
    autocorr: np.ndarray,
    key: KeyMaterial,
    nonce: bytes | None = None,
) -> dict:
    """Encrypt a 2D [0, 1] autocorrelation array with HMAC-SHA256 CTR + EtM."""
    arr = np.asarray(autocorr, dtype=np.float32)
    if arr.ndim != 2 or arr.size == 0 or not np.isfinite(arr).all():
        raise ValueError("Expected a non-empty finite 2D array")

    master = derive_key_bytes(key)
    enc_key, mac_key = _split_subkeys(master)

    if nonce is None:
        nonce = secrets.token_bytes(NONCE_BYTES)
    elif len(nonce) != NONCE_BYTES:
        raise ValueError(f"Expected {NONCE_BYTES}-byte nonce")

    # Quantize to 8-bit image bytes for standard ciphertext statistics (entropy/NPCR/UACI)
    plaintext_u8 = np.rint(np.clip(arr, 0.0, 1.0) * 255.0).astype(np.uint8)
    raw = plaintext_u8.tobytes()
    stream = _hmac_keystream(enc_key, nonce, len(raw))
    cipher_bytes = bytes(a ^ b for a, b in zip(raw, stream))

    header = struct.pack(">II", arr.shape[0], arr.shape[1])
    tag = hmac.new(mac_key, header + nonce + cipher_bytes, hashlib.sha256).digest()
    cipher_img = np.frombuffer(cipher_bytes, dtype=np.uint8).reshape(arr.shape).astype(np.float32) / 255.0

    return {
        "shape": (int(arr.shape[0]), int(arr.shape[1])),
        "nonce": nonce,
        "ciphertext": cipher_bytes,
        "ciphertext_image": cipher_img,
        "tag": tag,
        "algorithm": "HMAC-SHA256-CTR-EtM (256-bit key, 128-bit nonce)",
    }


def decrypt_autocorrelation(package: dict, key: KeyMaterial) -> np.ndarray:
    """Authenticate and decrypt a package produced by ``encrypt_autocorrelation``."""
    master = derive_key_bytes(key)
    enc_key, mac_key = _split_subkeys(master)

    h, w = package["shape"]
    nonce = package["nonce"]
    cipher_bytes = package["ciphertext"]
    tag = package["tag"]

    header = struct.pack(">II", int(h), int(w))
    expected_tag = hmac.new(mac_key, header + nonce + cipher_bytes, hashlib.sha256).digest()
    if not hmac.compare_digest(tag, expected_tag):
        raise ValueError("Authentication failed: wrong key or tampered ciphertext")

    stream = _hmac_keystream(enc_key, nonce, len(cipher_bytes))
    raw = bytes(a ^ b for a, b in zip(cipher_bytes, stream))
    return np.frombuffer(raw, dtype=np.uint8).reshape((int(h), int(w))).astype(np.float32) / 255.0
