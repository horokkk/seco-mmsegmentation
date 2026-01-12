#!/usr/bin/env bash
set -euo pipefail

ENV_NAME="${1:-mmseg_t23}"
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MMSEG_DIR="${REPO_ROOT}/third_party/mmsegmentation"

echo "[1/5] Activate conda env: ${ENV_NAME}"
source ~/miniconda3/etc/profile.d/conda.sh
conda activate "${ENV_NAME}"

echo "[2/5] Install mmsegmentation (editable) from submodule"
cd "${MMSEG_DIR}"
pip install -U pip setuptools wheel
pip install -e .

echo "[3/5] Patch mmseg to allow MMCV==2.2.0 (idempotent)"
INIT_PY="${MMSEG_DIR}/mmseg/__init__.py"
if ! grep -q "mmcv_version <= mmcv_max_version" "${INIT_PY}"; then
  cp "${INIT_PY}" "${INIT_PY}.bak"
  sed -i 's/mmcv_version < mmcv_max_version/mmcv_version <= mmcv_max_version/' "${INIT_PY}"
  echo "  - patched: ${INIT_PY}"
else
  echo "  - already patched"
fi

echo "[4/5] Quick import check"
python - <<'PY'
import mmcv, mmengine, mmseg
print("mmcv:", mmcv.__version__)
print("mmengine:", mmengine.__version__)
print("mmseg:", mmseg.__version__)
print("mmseg file:", mmseg.__file__)
PY

echo "[5/5] Done."
