import os
import torch

SRC = "/media/data/jiyoonkim/semcl/outputs/semcl_r50_pretrain/ckpt/coco/resnet50/paired/batchsize0032/coco_resnet50_paired_ecd0002ep30000itbatchsize0032_crop224.pth.tar"
DST = "/media/data/jiyoonkim/semcl/outputs/semcl_r50_pretrain/semcl_r50_base_encoder_only_FIXED.pth"

ckpt = torch.load(SRC, map_location="cpu")

print("Top-level type:", type(ckpt))
if isinstance(ckpt, dict):
    print("Top-level keys:", list(ckpt.keys())[:50])

# 1) ckpt 안에서 "모델 파라미터 dict"를 찾아내기
#   - 어떤 repo는 ckpt['model']
#   - 어떤 repo는 ckpt['state_dict']
#   - 어떤 repo는 ckpt['state_dict']['model']
#   - 어떤 repo는 ckpt['model_state_dict'] 등
def looks_like_state_dict(d):
    return isinstance(d, dict) and len(d) > 0 and any(torch.is_tensor(v) for v in d.values())

def find_state_dict(obj, prefix=""):
    if looks_like_state_dict(obj):
        return prefix, obj
    if isinstance(obj, dict):
        for k, v in obj.items():
            p, sd = find_state_dict(v, f"{prefix}.{k}" if prefix else str(k))
            if sd is not None:
                return p, sd
    return None, None

where, sd = find_state_dict(ckpt)
print("FOUND weights at:", where)
print("Num weight keys:", 0 if sd is None else len(sd))
print("Example weight keys:", [] if sd is None else list(sd.keys())[:20])

if sd is None:
    raise RuntimeError("Cannot find any tensor state_dict inside the checkpoint.")

# 2) backbone에 해당하는 prefix 찾기 (SemCL/MoCo 계열에서 흔함)
prefix_candidates = [
    "module.base_encoder.",
    "base_encoder.",
    "module.encoder_q.",
    "encoder_q.",
    "module.backbone.",
    "backbone.",
    "module.",  # ddp wrapper only
]

found_prefix = None
for p in prefix_candidates:
    if any(k.startswith(p) for k in sd.keys()):
        found_prefix = p
        break

new_sd = {}
if found_prefix is None:
    # prefix 없이 이미 backbone 형태일 수도 있음
    if any(("layer1." in k or "conv1." in k or "stem." in k) for k in sd.keys()):
        print("No known prefix found; using raw keys as backbone (dropping fc/head).")
        for k, v in sd.items():
            if k.startswith("fc.") or k.startswith("head."):
                continue
            new_sd[k] = v
    else:
        # 여기까지 오면 prefix 후보가 부족한 경우라서 키를 더 보고 결정해야 함
        raise RuntimeError("Backbone prefix not found. Please inspect the 'Example weight keys' above.")
else:
    print("Using backbone prefix:", found_prefix)
    for k, v in sd.items():
        if not k.startswith(found_prefix):
            continue
        kk = k[len(found_prefix):]
        if kk.startswith("fc.") or kk.startswith("head."):
            continue
        new_sd[kk] = v

print("Extracted backbone keys:", len(new_sd))
print("First extracted keys:", list(new_sd.keys())[:30])

# 3) 저장
os.makedirs(os.path.dirname(DST), exist_ok=True)
torch.save({"state_dict": new_sd}, DST)
print("Saved to:", DST)

# 4) ResNet vs ResNetV1c 힌트(Stem) 출력
for k, v in new_sd.items():
    if "conv1.weight" in k or "stem" in k:
        print("Stem hint:", k, tuple(v.shape))
        break
