import torch

SRC = ":/media/data/jiyoonkim/semcl/outputs/semcl_r50_pretrain/semcl_r50_base_encoder_only.pth"
ckpt = torch.load(SRC, map_location="cpu")

print("type:", type(ckpt))
if isinstance(ckpt, dict):
    print("top keys:", list(ckpt.keys())[:50])
else:
    print("not a dict")
