#!/usr/bin/env bash
set -eo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
venv_dir=.venv
if [[ "$PWD" == /workspace/neuromorphic-encryption ]]; then
    venv_dir=/workspace/neuromorphic-venv
fi
python -m venv --system-site-packages "$venv_dir"
source "$venv_dir/bin/activate"
python -m pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu torch==2.8.0+cpu
python -m pip install --no-cache-dir numpy==2.3.5 pillow==13.0.0 matplotlib==3.10.8 scikit-image==0.25.2
python - <<'PY'
from pathlib import Path

import matplotlib
import models.unet
import utils.dataset
import utils.speckle_physics

for module in (models.unet, utils.dataset, utils.speckle_physics):
    expected = Path.cwd().joinpath(*module.__name__.split(".")).with_suffix(".py")
    if Path(module.__file__).resolve() != expected:
        raise ImportError(f"Expected {expected}, loaded {module.__file__}")
PY
