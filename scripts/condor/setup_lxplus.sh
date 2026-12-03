#!/usr/bin/env bash
# One-time setup on lxplus: a Python environment with the requirements (CUDA PyTorch).
#
#   bash scripts/condor/setup_lxplus.sh /eos/user/j/jjipipob/sndclf-env
#
# The environment goes on EOS because PyTorch with CUDA needs ~5 GB (more than the AFS
# home quota). --no-cache-dir keeps pip from filling the AFS home with downloads.
set -euo pipefail
ENV_DIR=${1:?usage: bash scripts/condor/setup_lxplus.sh ENV_DIR}
python3 -m venv "$ENV_DIR"
# shellcheck disable=SC1091
source "$ENV_DIR/bin/activate"
python -m pip install --no-cache-dir -U pip
python -m pip install --no-cache-dir torch numpy scikit-learn pyyaml matplotlib
python -c "import torch, sklearn, yaml, matplotlib; print('torch', torch.__version__, '| built for CUDA', torch.version.cuda)"
echo "Ready. Submit jobs with: env=$ENV_DIR/bin/activate"
