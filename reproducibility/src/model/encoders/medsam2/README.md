# MedSAM2

This is the encoder `medsam2` (arXiv:2504.03600). The wrapper builds the model with the repository's own `build_sam2` and uses only its image encoder.

| | |
| --- | --- |
| Repository | https://github.com/bowang-lab/MedSAM2 |
| Commit | `main` @ `332f30d420f1d1b08e2a79b3ae6a602458808383` |
| Config | `sam2/configs/sam2.1_hiera_t512.yaml`, in the repository |
| Checkpoint | `MedSAM2_latest.pt` (sha256 `c92743b99f00d078bf32a3afcc38aaa9faf1c1692dffe3eaa7a90938c1991060`) from https://huggingface.co/wanglab/MedSAM2 |
| License | Code Apache-2.0, weights CC BY-SA 4.0 |

```bash
git clone https://github.com/bowang-lab/MedSAM2.git models/medsam2
git -C models/medsam2 checkout 332f30d420f1d1b08e2a79b3ae6a602458808383
hf download wanglab/MedSAM2 MedSAM2_latest.pt --local-dir models/medsam2/checkpoints
pip install hydra-core==1.3.7
```

The slices are not resized to 512. Each slice is padded to a multiple of 32. The features are the 256 channels of the stride-16 level of the feature pyramid.
