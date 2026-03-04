import torch

ckpt = torch.load(
    '/media/data/jiyoonkim/semcl/outputs/semcl_r50_pretrain/semcl_r50_base_encoder_only.pth',
    map_location='cpu'
)

sd = ckpt.get('state_dict', ckpt)
keys = list(sd.keys())

print(keys[:30])

for k in keys:
    if 'conv1' in k and k.endswith('weight'):
        print('conv1 weight:', k, sd[k].shape)
        break
