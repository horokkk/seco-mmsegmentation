#!/usr/bin/env bash
set -e

ENV_NAME=${1:-mmseg_t23}
GPU=${2:-0}

source ~/miniconda3/etc/profile.d/conda.sh
conda activate ${ENV_NAME}

export CUDA_VISIBLE_DEVICES=${GPU}

python third_party/mmsegmentation/tools/train.py \
  configs/semcl_ablation/dlv3p_r50_voc12aug_imagenet.py \
  --work-dir work_dirs/semcl_ablation/dlv3p_r50_voc12aug_imagenet
