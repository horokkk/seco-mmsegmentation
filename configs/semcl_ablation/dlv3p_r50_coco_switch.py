# 공식 COCO-Stuff164k DeepLabV3 config를 base로!
_base_ = '../../third_party/mmsegmentation/configs/deeplabv3/deeplabv3_r50-d8_4xb4-80k_coco-stuff164k-512x512.py'

# =========================
# Choose: "imagenet" | "ours" | "semcl"
PRETRAIN_TAG = 'ours'
# =========================

CKPT_MAP = dict(
    imagenet='/media/data/jiyoonkim/model/openmmlab/torchvision_resnet50_imagenet1k_v1.pth',
    ours='/media/data/jiyoonkim/model/ours_r50_backbone_only_20251128-163138.pth',
    semcl='/media/data/jiyoonkim/semcl/outputs/semcl_r50_pretrain/semcl_r50_base_encoder_only_FIXED.pth',
)
assert PRETRAIN_TAG in CKPT_MAP, f'Unknown PRETRAIN_TAG={PRETRAIN_TAG}'

# ---- dataset root ----
data_root = '/media/data/jiyoonkim/seco-mmsegmentation/coco_stuff164k/'

# base config가 이미 coco-stuff dataloader/pipeline 들고 있음.
# 네 경로만 override하면 되는 게 가장 깔끔함.
train_dataloader = dict(dataset=dict(data_root=data_root))
val_dataloader   = dict(dataset=dict(data_root=data_root))
test_dataloader  = val_dataloader

# ---- model override (backbone 완전 교체) ----
model = dict(
    # segmentor 레벨 pretrained도 혹시 있으면 끄기
    pretrained=None,
    backbone=dict(
    _delete_=True, # ✅ base backbone 설정(특히 pretrained)을 통째로 삭제
    type='ResNetV1c', # base가 ResNetV1c였으니 그대로
    depth=50,
    num_stages=4,
    out_indices=(0, 1, 2, 3),
    dilations=(1, 1, 2, 4),
    strides=(1, 2, 1, 1),
    norm_cfg=dict(type='SyncBN', requires_grad=True),
    norm_eval=False,
    style='pytorch',
    contract_dilation=True,


    # ❗여기서 pretrained 키를 절대 넣지 말고 init_cfg만
    init_cfg=dict(type='Pretrained', checkpoint=CKPT_MAP[PRETRAIN_TAG]),
    ),
)

# (안전장치) COCO-Stuff164k는 171 classes, ignore_index=255가 기본
# base config가 이미 맞춰놨겠지만, 혹시 모르니 head num_classes는 고정해도 OK
model.update(
    decode_head=dict(num_classes=171),
    auxiliary_head=dict(num_classes=171),
)

