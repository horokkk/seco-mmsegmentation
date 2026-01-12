#!/usr/bin/env bash
set -euo pipefail

ENV_NAME="${1:-mmseg_t23}"
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
THIRD_PARTY_MMSEG="${REPO_ROOT}/third_party/mmsegmentation"

echo "[1/6] Activate conda env: ${ENV_NAME}"
# conda activate가 비-interactive에서 안 먹는 경우가 많아서 이렇게 처리
source ~/miniconda3/etc/profile.d/conda.sh
conda activate "${ENV_NAME}"

echo "[2/6] Sanity check python/pip"
which python
python -V
pip -V

echo "[3/6] Install deps (mmengine/mmcv already installed assumed)"
# 필요하면 여기에서 고정 가능:
# pip install -U "mmengine==0.10.7"
# pip install -U "mmcv==2.2.0" -f https://download.openmmlab.com/mmcv/dist/cu121/torch2.4/index.html --only-binary :all:

echo "[4/6] Install third_party mmsegmentation (editable)"
cd "${THIRD_PARTY_MMSEG}"
pip install -e .

echo "[5/6] Patch mmseg version check to allow MMCV==2.2.0"
INIT_PY="${THIRD_PARTY_MMSEG}/mmseg/__init__.py"
if ! grep -q "mmcv_version <= mmcv_max_version" "${INIT_PY}"; then
  cp "${INIT_PY}" "${INIT_PY}.bak"
  sed -i 's/mmcv_version < mmcv_max_version/mmcv_version <= mmcv_max_version/' "${INIT_PY}"
  echo "  - patched: ${INIT_PY}"
else
  echo "  - already patched"
fi

echo "[6/6] Quick import check"
python - <<'PY'
import mmcv, mmengine
import mmseg
print("mmcv:", mmcv.__version__)
print("mmengine:", mmengine.__version__)
print("mmseg:", mmseg.__version__)
print("mmseg file:", mmseg.__file__)
PY

echo "setup_mmseg.sh done."
