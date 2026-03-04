_base_ = ['./dlv3p_r50_voc12aug_imagenet.py']

ours_ckpt = '/media/data/jiyoonkim/model/ours_r50_backbone_only_20251128-163138.pth'

model = dict(
    backbone=dict(
        init_cfg=dict(type='Pretrained', checkpoint=ours_ckpt)
    )
)

work_dir = 'work_dirs/semcl_ablation/dlv3p_r50_voc12aug_ours_20251128'