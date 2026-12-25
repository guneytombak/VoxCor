# V-JEPA 2.1 ViT-L/16

This is the encoder `vjepa21` (arXiv:2603.14482), the ViT-L/16 video encoder of V-JEPA 2.1 distilled from ViT-G. The wrapper builds it as the repository's `vjepa2_1_vit_large_384` does and loads the checkpoint's `ema_encoder`.

| | |
| --- | --- |
| Repository | https://github.com/facebookresearch/vjepa2 |
| Commit | `main` @ `204698b45b3712590f06245fbfba32d3be539812` |
| Checkpoint | `vjepa2_1_vitl_dist_vitG_384.pt` (sha256 `7ea9b7cb4a75d10644a8a8d42cff9e177b10dca8f02173f0eaf2b0bed82838c6`) from https://dl.fbaipublicfiles.com/vjepa2/vjepa2_1_vitl_dist_vitG_384.pt |
| License | MIT |

```bash
git clone https://github.com/facebookresearch/vjepa2.git models/vjepa2
git -C models/vjepa2 checkout 204698b45b3712590f06245fbfba32d3be539812
curl -L --create-dirs -o models/vjepa2/checkpoints/vjepa2_1_vitl_dist_vitG_384.pt \
    https://dl.fbaipublicfiles.com/vjepa2/vjepa2_1_vitl_dist_vitG_384.pt
pip install timm==1.0.22 einops==0.8.2
```

The repository's modules import each other as the packages `src` and `app`, which clash with this repository's `src`. The wrapper therefore runs the five modules it needs under a private package name and rewrites only their import lines in memory. No file of the clone is changed. Each slice is a clip of one frame. The attention kernel is left to the repository's code, as in the paper's runs.
