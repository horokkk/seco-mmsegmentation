_base_ = '../../third_party/mmsegmentation/configs/deeplabv3plus/deeplabv3plus_r50-d8_4xb4-40k_voc12aug-512x512.py'

# =========================
# Choose: "imagenet" | "ours" | "semcl"
PRETRAIN_TAG = 'ours'
# =========================

CKPT_MAP = dict(
    imagenet='open-mmlab://resnet50',
    ours='/media/data/jiyoonkim/model/ours_r50_backbone_only_20251128-163138.pth',   # /media/data/jiyoonkim/model/ours_r50_backbone_only_20251128-163138.pth',
    semcl='/media/data/jiyoonkim/semcl/outputs/semcl_r50_pretrain/semcl_r50_base_encoder_only_FIXED.pth',
)
assert PRETRAIN_TAG in CKPT_MAP, f'Unknown PRETRAIN_TAG={PRETRAIN_TAG}'


# ---- dataset root ----
data_root = '/media/data/jiyoonkim/datasets/VOCdevkit/VOC2012'

# ---- pipelines ----
train_pipeline = [
    dict(type='LoadImageFromFile'),
    dict(type='LoadAnnotations'),
    dict(type='RandomResize', scale=(2048, 512), ratio_range=(0.5, 2.0), keep_ratio=True),
    dict(type='RandomCrop', crop_size=(512, 512), cat_max_ratio=0.75),
    dict(type='RandomFlip', prob=0.5),
    dict(type='PhotoMetricDistortion'),
    dict(type='Pad', size=(512, 512)),
    dict(type='PackSegInputs'),
]

test_pipeline = [
    dict(type='LoadImageFromFile'),
    dict(type='Resize', scale=(2048, 512), keep_ratio=True),
    dict(type='LoadAnnotations'),
    dict(type='PackSegInputs'),
]

# ---- dataloaders override ----
train_dataloader = dict(
    dataset=dict(
        type='ConcatDataset',
        datasets=[
            dict(
                type='PascalVOCDataset',
                data_root=data_root,
                data_prefix=dict(img_path='JPEGImages', seg_map_path='SegmentationClass'),
                ann_file='ImageSets/Segmentation/train.txt',
                pipeline=train_pipeline,
            ),
        ],
    )
)

val_dataloader = dict(
    dataset=dict(
        type='PascalVOCDataset',
        data_root=data_root,
        data_prefix=dict(img_path='JPEGImages', seg_map_path='SegmentationClass'),
        ann_file='ImageSets/Segmentation/val.txt',
        pipeline=test_pipeline,
    )
)

test_dataloader = val_dataloader


# ---- model override: backbone 구조를 v1로 강제 + checkpoint switch ----
model = dict(
    pretrained=None,  # segmentor 레벨 pretrained OFF
    backbone=dict(
        type='ResNet',
        depth=50,
        num_stages=4,
        out_indices=(0, 1, 2, 3),
        dilations=(1, 1, 2, 4),
        strides=(1, 2, 1, 1),
        norm_cfg=dict(type='SyncBN', requires_grad=True),
        norm_eval=False,
        style='pytorch',
        deep_stem=False,
        avg_down=False,
        contract_dilation=True,
        pretrained=None,
        # for ours&semcl: init_cfg=dict(type='Pretrained', checkpoint=CKPT_MAP[PRETRAIN_TAG]),

        # for imagenet : 
        init_cfg=dict(
            type='Pretrained',
            checkpoint='/media/data/jiyoonkim/model/openmmlab/torchvision_resnet50_imagenet1k_v1.pth'
        )
    )
)
