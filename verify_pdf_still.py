"""Check the embedded page 34 still against the first decoded RGB video frame."""
import argparse
from hashlib import sha256
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

from PIL import Image


def verify(pdf, video):
    with TemporaryDirectory() as directory:
        stem = Path(directory) / "still"
        subprocess.run(["pdfimages", "-f", "34", "-l", "34", "-png", pdf, stem], check=True)
        path, = stem.parent.glob("still-*.png")
        with Image.open(path) as image:
            if image.mode != "RGB" or image.size != (640, 480):
                raise ValueError("Expected a single 640 × 480 RGB still on PDF page 34")
            pixels = image.tobytes()
    frame = subprocess.check_output(["ffmpeg", "-v", "error", "-xerror", "-i", video,
                                     "-frames:v", "1", "-pix_fmt", "rgb24", "-f", "rawvideo", "-"])
    if pixels != frame:
        raise ValueError("Decoded RGB data differ")
    return sha256(pixels).hexdigest()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pdf", type=Path)
    parser.add_argument("video", type=Path)
    args = parser.parse_args()
    print(verify(args.pdf, args.video))
