# MedDINOv3

This is the encoder `meddinov3`, MedDINOv3's ViT-B/16 pretrained on CT (arXiv:2509.02379). The network is `vit_base` of the DINOv3 code, which MedDINOv3's training code also uses. It is imported from the DINOv3 clone of `../dinov3/README.md`. Only the checkpoint comes from MedDINOv3, and the wrapper uses the weights of its EMA network.

| | |
| --- | --- |
| Repository | https://github.com/ricklisz/MedDINOv3, `main` @ `a2460c2547899283446e520b84523454f7e25608` (model card, not needed to run) |
| Checkpoint | `model.pth` (sha256 `492b2b96c00e9d3b93ba3b07a8d387aa2196b5e04698378fcc23049b447966d2`) from https://huggingface.co/ricklisz123/MedDINOv3-ViTB-16-CT-3M, revision `20d233b0ce1b1f93c46550787cf4b409a6f4a95e` |
| License | Apache-2.0 |

```bash
hf download ricklisz123/MedDINOv3-ViTB-16-CT-3M model.pth \
    --revision 20d233b0ce1b1f93c46550787cf4b409a6f4a95e --local-dir models/meddinov3
```

The wrapper applies MedDINOv3's own intensity rule to CT. It z-scores MR, T1w and T2w. There is no ImageNet normalization.
