# DINOv3 ViT-S/16, ViT-B/16, ViT-H+/16

These are the encoders `dinov3-s`, `dinov3-b` and `dinov3-h+` (arXiv:2508.10104). They use VoxCor's DINOv3 encoder `voxcor.DINOv3L`, which also gives the DINOv3-L features, with another model and checkpoint of the same repository.

| | |
| --- | --- |
| Repository | https://github.com/facebookresearch/dinov3 |
| Commit | `main` @ `ffb4bb89c6558ca3244655c25a3955d01788b732` |
| Checkpoints | `dinov3_vits16_pretrain_lvd1689m-08c60483.pth`, `dinov3_vitb16_pretrain_lvd1689m-73cec8be.pth` and `dinov3_vith16plus_pretrain_lvd1689m-7c1da9a5.pth`, from Meta's download form linked in the repository's README. The names end in a sha256 prefix. |
| License | DINOv3 License |

```bash
git clone https://github.com/facebookresearch/dinov3.git models/dinov3
git -C models/dinov3 checkout ffb4bb89c6558ca3244655c25a3955d01788b732
# download the checkpoints through the form linked in models/dinov3/README.md into models/dinov3/ckpts/
```

On first use, `torch.hub` copies a local checkpoint into its cache in `$TORCH_HOME/hub/checkpoints`.
