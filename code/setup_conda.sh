#!/usr/bin/env bash
# Create the conda environment for code/ (run once on the server; not part of run_all.sh).
#
#   bash setup_conda.sh                 # env "aqm", Python 3.11, PyTorch with CUDA from PyPI
#   ENV=aqm2 PY=3.12 bash setup_conda.sh
#   TORCH_INDEX=https://download.pytorch.org/whl/cu121 bash setup_conda.sh   # pin a CUDA build
#
# Afterwards:   conda activate aqm && ./run_all.sh selftest && ./run_all.sh full
set -euo pipefail
cd "$(dirname "$0")"
ENV="${ENV:-aqm}"
PY="${PY:-3.11}"

if ! command -v conda >/dev/null 2>&1; then
  echo "conda not found. Install Miniconda first, e.g.:"
  echo "  wget https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh && bash Miniconda3-latest-Linux-x86_64.sh -b -p \$HOME/miniconda3"
  echo "  source \$HOME/miniconda3/bin/activate && conda init"
  exit 1
fi

if conda env list | awk '{print $1}' | grep -qx "$ENV"; then
  echo "conda env '$ENV' exists; updating packages"
else
  conda create -y -n "$ENV" "python=$PY"
fi

if [[ -n "${TORCH_INDEX:-}" ]]; then
  conda run -n "$ENV" pip install torch --index-url "$TORCH_INDEX"
fi
conda run -n "$ENV" pip install -r requirements.txt

conda run -n "$ENV" python - <<'EOF'
import torch, numpy, scipy, cvxpy
print("torch", torch.__version__, "| CUDA available:", torch.cuda.is_available(), "| GPUs:", torch.cuda.device_count())
for i in range(torch.cuda.device_count()):
    print("  ", i, torch.cuda.get_device_name(i))
print("numpy", numpy.__version__, "| scipy", scipy.__version__, "| cvxpy", cvxpy.__version__)
EOF
echo "done:  conda activate $ENV"
