#!/usr/bin/env bash
set -eo pipefail
cd /workspace/neuromorphic-encryption
python -m venv --system-site-packages /workspace/neuromorphic-venv
source /workspace/neuromorphic-venv/bin/activate
python -m pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu torch==2.8.0+cpu
python -m pip install --no-cache-dir numpy==2.3.5 pillow==13.0.0 matplotlib==3.10.8
git fetch --no-tags origin models utils
deps="$VIRTUAL_ENV/repo-modules"
mkdir -p "$deps/models" "$deps/utils"
git archive 5a478e5cf94720e7ee6cd29fca30aec0cbf457e0 __init__.py unet.py | tar -x -C "$deps/models"
git archive 30bfc404043bf0ed3eacc14ae7a13b8da7345310 __init__.py dataset.py speckle_physics.py | tar -x -C "$deps/utils"
echo "$deps" > "$(python -c 'import site; print(site.getsitepackages()[0])')/neuromorphic.pth"
python -c 'import models.unet, utils.dataset, matplotlib'
