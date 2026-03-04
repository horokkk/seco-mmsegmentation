import torch

SRC = "/media/data/jiyoonkim/semcl/outputs/semcl_r50_pretrain/ckpt/coco/resnet50/paired/batchsize0032/coco_resnet50_paired_ecd0002ep30000itbatchsize0032_crop224.pth.tar"  # ← 원본 full ckpt
DST = "/media/data/jiyoonkim/semcl/outputs/semcl_r50_pretrain/semcl_r50_base_encoder_only_FIXED.pth"

ckpt = torch.load(SRC, map_location="cpu")
sd = ckpt["state_dict"] if isinstance(ckpt, dict) and "state_dict" in ckpt else ckpt

print("Total keys in SRC state_dict:", len(sd))
print("Example keys:", list(sd.keys())[:20])

# 흔히 등장하는 backbone prefix 후보들
prefix_candidates = [
    "module.base_encoder.",
    "base_encoder.",
    "module.encoder_q.",
    "encoder_q.",
    "module.backbone.",
    "backbone.",
]

# 실제로 포함되는 prefix를 찾아서 선택
found_prefix = None
for p in prefix_candidates:
    if any(k.startswith(p) for k in sd.keys()):
        found_prefix = p
        break

if found_prefix is None:
    # 그래도 못 찾으면, conv1/layer1 등으로 추정 (resnet일 확률 높음)
    # 이 경우는 “이미 prefix 없이 순수 backbone state_dict”일 수 있음
    if any(("layer1." in k or "conv1." in k) for k in sd.keys()):
        print("No known prefix found; assuming sd is already backbone-like.")
        new_sd = {k: v for k, v in sd.items() if not (k.startswith("fc.") or k.startswith("head."))}
    else:
        raise RuntimeError("Cannot find backbone keys. Please inspect SRC keys above.")
else:
    print("Using prefix:", found_prefix)
    new_sd = {}
    for k, v in sd.items():
        if not k.startswith(found_prefix):
            continue
        kk = k[len(found_prefix):]
        if kk.startswith("fc.") or kk.startswith("head."):
            continue
        new_sd[kk] = v

print("Extracted backbone keys:", len(new_sd))
print("First extracted keys:", list(new_sd.keys())[:20])

torch.save({"state_dict": new_sd}, DST)
print("Saved to:", DST)

