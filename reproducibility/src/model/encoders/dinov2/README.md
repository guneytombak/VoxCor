# DINOv2 ViT-L/14

This is the encoder `dinov2-l` (arXiv:2304.07193). The wrapper builds the network with the repository's `torch.hub` entry `dinov2_vitl14` and loads the local checkpoint.

| | |
| --- | --- |
| Repository | https://github.com/facebookresearch/dinov2 |
| Commit | `main` @ `e1277af2ba9496fbadf7aec6eba56e8d882d1e35` |
| Checkpoint | `dinov2_vitl14_pretrain.pth` (sha256 `d5383ea8f4877b2472eb973e0fd72d557c7da5d3611bd527ceeb1d7162cbf428`) from https://dl.fbaipublicfiles.com/dinov2/dinov2_vitl14/dinov2_vitl14_pretrain.pth |
| License | Apache-2.0 |

```bash
git clone https://github.com/facebookresearch/dinov2.git models/dinov2
git -C models/dinov2 checkout e1277af2ba9496fbadf7aec6eba56e8d882d1e35
curl -L -o models/dinov2/dinov2_vitl14_pretrain.pth \
    https://dl.fbaipublicfiles.com/dinov2/dinov2_vitl14/dinov2_vitl14_pretrain.pth
pip install xformers==0.0.35
```

The patches are 14 pixels wide, so the slices are padded to multiples of 14. The paper's runs used xformers' memory-efficient attention, which DINOv2 selects itself when xformers is installed. Without xformers, DINOv2's plain attention gives slightly different features.
