_base_ = '../../third_party/mmsegmentation/configs/deeplabv3plus/deeplabv3plus_r50-d8_4xb4-40k_voc12aug-512x512.py'

model = dict(
    pretrained=None,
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
        init_cfg=dict(
            type='Pretrained',
            checkpoint='/media/data/jiyoonkim/semcl/outputs/semcl_r50_pretrain/semcl_r50_base_encoder_only_FIXED.pth'
        )
    )
)

# ===== FORCE override dataloaders (NO 'datasets' ANYWHERE) =====
voc12_root = '/media/data/jiyoonkim/datasets/VOCdevkit/VOC2012'
vocaug_root = '/media/data/jiyoonkim/datasets/VOCaug/benchmark_RELEASE/dataset'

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

train_dataloader = dict(
    _delete_=True,
    batch_size=4,
    num_workers=4,
    persistent_workers=True,
    sampler=dict(type='InfiniteSampler', shuffle=True),
    dataset=dict(
        type='RepeatDataset',
        times=1,
        dataset=dict(   # ✅ 단수 dataset
            type='PascalVOCDataset',
            data_root=vocaug_root,
            data_prefix=dict(
                img_path='img',
                seg_map_path='cls_png',  
            ),
            ann_file='trainaug.txt',
            pipeline=train_pipeline,
        )
    )
)

val_dataloader = dict(
    _delete_=True,
    batch_size=1,
    num_workers=4,
    persistent_workers=True,
    sampler=dict(type='DefaultSampler', shuffle=False),
    dataset=dict(
        type='PascalVOCDataset',
        data_root=voc12_root,
        data_prefix=dict(
            img_path='JPEGImages',
            seg_map_path='SegmentationClass',
        ),
        ann_file='ImageSets/Segmentation/val.txt',
        pipeline=test_pipeline,
    )
)
test_dataloader = val_dataloader




# _base_ = [
#    './dlv3p_r50_voc12aug_imagenet.py'
# ]

# SemCL backbone checkpoint
# semcl_ckpt = '/media/data/jiyoonkim/model/semcl/outputs/semcl_r50_pretrain/semcl_r50_base_encoder_only.pth'

# model = dict(ak
#    backbone=dict(
#        init_cfg=dict(
#            type='Pretrained',
#            checkpoint=semcl_ckpt
#        )
#    )
# )

# work_dir = 'work_dirs/semcl_ablation/dlv3p_r50_voc12aug_semcl'