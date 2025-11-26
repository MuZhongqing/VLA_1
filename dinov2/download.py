import torch
# 第一次运行会自动把权重缓存到 ~/.cache/torch/hub/
dinov2_vits14 = torch.hub.load('facebookresearch/dinov2', 'dinov2_vits14')