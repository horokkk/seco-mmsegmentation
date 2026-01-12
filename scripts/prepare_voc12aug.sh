#!/usr/bin/env bash
set -euo pipefail

VOC_ROOT="/media/data/jiyoonkim/datasets/VOCdevkit"
SBD_ROOT="/media/data/jiyoonkim/datasets/VOCaug/benchmark_RELEASE/dataset"

# mmseg가 기대하는 경로 형태로 맞춰주기 위한 링크
# (원본 데이터는 안건드리고 링크만 생성)
echo "[1/4] Make expected aliases in VOCaug"
mkdir -p "/media/data/jiyoonkim/datasets/VOCaug/dataset"

# dataset 폴더 자체를 통째로 alias
# VOCaug/dataset -> VOCaug/benchmark_RELEASE/dataset
if [ ! -e "/media/data/jiyoonkim/datasets/VOCaug/dataset/img" ]; then
  ln -s "$SBD_ROOT/img" "/media/data/jiyoonkim/datasets/VOCaug/dataset/img"
fi

# cls -> cls_png alias (mmseg script가 dataset/cls를 찾는 경우 대응)
if [ ! -e "/media/data/jiyoonkim/datasets/VOCaug/dataset/cls" ]; then
  ln -s "$SBD_ROOT/cls_png" "/media/data/jiyoonkim/datasets/VOCaug/dataset/cls"
fi

# trainaug.txt도 alias
if [ ! -e "/media/data/jiyoonkim/datasets/VOCaug/dataset/trainaug.txt" ]; then
  ln -s "$SBD_ROOT/trainaug.txt" "/media/data/jiyoonkim/datasets/VOCaug/dataset/trainaug.txt"
fi

echo "[2/4] Run mmseg converter voc_aug.py"
cd third_party/mmsegmentation || cd mmseg_main  # 환경에 맞춰 둘 중 하나
python tools/dataset_converters/voc_aug.py \
  "$VOC_ROOT" \
  "/media/data/jiyoonkim/datasets/VOCaug" \
  --nproc 8

echo "[3/4] Link trainaug.txt into VOC ImageSets (optional)"
TARGET="$VOC_ROOT/VOC2012/ImageSets/Segmentation/trainaug.txt"
if [ ! -e "$TARGET" ]; then
  ln -s "/media/data/jiyoonkim/datasets/VOCaug/benchmark_RELEASE/dataset/trainaug.txt" "$TARGET"
fi

echo "[4/4] Done. Now use voc12aug configs."
echo "prepare_voc12aug.sh done."
