"""Compare an embedded PDF still to video frames for source attribution only."""
import argparse
import subprocess
import numpy as np
from PIL import Image


def rank(video, still, width):
    with Image.open(still) as im:
        height = round(im.height * width / im.width)
        ref = np.asarray(im.convert("L").resize((width, height), Image.Resampling.BOX),
                         dtype=np.float64).ravel()
    data = subprocess.check_output([
        "ffmpeg", "-v", "error", "-xerror", "-i", video, "-map", "0:v:0",
        "-vf", f"scale={width}:{height}:flags=area", "-pix_fmt", "gray",
        "-f", "rawvideo", "-"
    ])
    frames = np.frombuffer(data, dtype=np.uint8).reshape(-1, ref.size).astype(float)
    ref -= ref.mean()
    frames -= frames.mean(axis=1, keepdims=True)
    scale = np.linalg.norm(frames, axis=1) * np.linalg.norm(ref)
    if np.any(scale == 0):
        raise ValueError("Constant frame or still")
    values = (frames @ ref) / scale
    print(width, height, len(values), [(int(i), round(float(values[i]), 5))
                                      for i in np.argsort(-values)[:3]])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video")
    parser.add_argument("still")
    args = parser.parse_args()
    for width in (128, 192, 256):
        rank(args.video, args.still, width)
