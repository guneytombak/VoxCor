# Further encoders

These are the encoders of the paper's encoder comparison beyond Curia-B and DINOv3-L (Appendix C.4.4, Fig. C.12). Curia-B and DINOv3-L are part of `voxcor/`. Importing `src.model.encoders` registers the others as VoxCor 2D encoders. A descriptor configuration names them like the two principal encoders, for example `encoder: "dinov3-s"`. Each folder holds the wrapper and a README with the upstream repository, commit, checkpoint and license.

| Name | Encoder | Folder |
| --- | --- | --- |
| `dinov3-s`, `dinov3-b`, `dinov3-h+` | DINOv3 ViT-S/16, ViT-B/16, ViT-H+/16 | `dinov3/` |
| `dinov2-l` | DINOv2 ViT-L/14 | `dinov2/` |
| `meddinov3` | MedDINOv3 ViT-B/16, pretrained on CT | `meddinov3/` |
| `medsam2` | MedSAM2 image encoder | `medsam2/` |
| `sam3` | SAM 3 image encoder | `sam3/` |
| `vjepa21` | V-JEPA 2.1 ViT-L/16 | `vjepa21/` |
