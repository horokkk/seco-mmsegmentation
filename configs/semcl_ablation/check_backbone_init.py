import torch
from mmengine.config import Config
from mmseg.registry import MODELS
from mmseg.utils import register_all_modules
register_all_modules()


cfg = Config.fromfile("./dlv3p_r50_voc12aug_switch.py")


model = MODELS.build(cfg.model)
model.init_weights()

w = model.backbone.conv1.weight
print("conv1.weight mean:", w.mean().item())
print("conv1.weight std :", w.std().item())
