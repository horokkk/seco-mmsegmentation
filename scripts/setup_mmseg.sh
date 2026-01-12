# mmsegmentation을 clone
# 원하는 commit으로 고정
# patch 적용
# editable install

#!/usr/bin/env bash
set -euo pipefail

# ===== user-editable =====
WORKDIR="${WORKDIR:-$(pwd)}"
MMSEG_DIR="${MMSEG_DIR:-$WORKDIR/third_party/mmsegmentation}"
MMSEG_REPO="${MMSEG_REPO:-https://github.com/open-mmlab/mmsegmentation.git}"

# ⚠️ 여기엔 "재현에 필요한 mmseg commit hash"를 박아야 함
# 지금 너는 main을 받아서 version이 1.2.2로 보이니까,
# 우선은 '릴리즈 1.2.2 태그'로 고정하는 걸 추천.
MMSEG_REF="${MMSEG_REF:-v1.2.2}"

PATCH_FILE="${PATCH_FILE:-$WORKDIR/patches/mmseg_allow_mmcv_2.2.0.patch}"
# =========================

echo "[1/5] Clone mmsegmentation into: $MMSEG_DIR"
mkdir -p "$(dirname "$MMSEG_DIR")"
if [ ! -d "$MMSEG_DIR/.git" ]; then
  git clone "$MMSEG_REPO" "$MMSEG_DIR"
else
  echo "  - already exists, skipping clone"
fi

echo "[2/5] Checkout ref: $MMSEG_REF"
cd "$MMSEG_DIR"
git fetch --all --tags
git checkout "$MMSEG_REF"

echo "[3/5] Apply patch: $PATCH_FILE"
# patch가 이미 적용됐으면 실패하니까 안전하게 처리
if git apply --check "$PATCH_FILE" >/dev/null 2>&1; then
  git apply "$PATCH_FILE"
  echo "  - patch applied"
else
  echo "  - patch already applied or not applicable; skip"
fi

echo "[4/5] Install mmsegmentation editable"
pip install -U pip setuptools wheel
pip install -e .

echo "[5/5] Quick import check"
python - <<'PY'
import mmcv, mmseg
print("mmcv:", mmcv.__version__)
print("mmseg:", mmseg.__version__)
print("mmseg file:", mmseg.__file__)
PY

echo "setup_mmseg.sh done."
