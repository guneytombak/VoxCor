"""DINOv3 ViT-S/16, ViT-B/16 and ViT-H+/16.

Each is VoxCor's DINOv3 encoder (``voxcor.DINOv3L``) with another model of the same
repository (``hub_name``) and its checkpoint. Input handling and output are those of
DINOv3-L.
"""

# name -> (torch.hub entry of the DINOv3 repository, checkpoint path)
CHECKPOINTS = {
    "dinov3-s": (
        "dinov3_vits16",
        "models/dinov3/ckpts/dinov3_vits16_pretrain_lvd1689m-08c60483.pth",
    ),
    "dinov3-b": (
        "dinov3_vitb16",
        "models/dinov3/ckpts/dinov3_vitb16_pretrain_lvd1689m-73cec8be.pth",
    ),
    "dinov3-h+": (
        "dinov3_vith16plus",
        "models/dinov3/ckpts/dinov3_vith16plus_pretrain_lvd1689m-7c1da9a5.pth",
    ),
}
