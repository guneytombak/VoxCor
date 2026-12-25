# VISTA3D-24

VISTA3D-24 takes the 48 features that enter the class head of VISTA3D (arXiv:2406.05285) and reduces them to 24 channels by a PCA over both modalities (Section 3.2, Appendix B.5). This folder holds the wrapper. The network is imported from the clone.

| | |
| --- | --- |
| Repository | https://github.com/Project-MONAI/VISTA, folder `vista3d/` |
| Commit | `main` @ `d4a8fe0dbf5cb4b76c531fccca8e29c1e6f6ee45` |
| Checkpoint | `vista3d_pretrained_model/model_monai1.3.pt` (sha256 `889042ab37dbb9f9b2467e4a91654fb3b56482b74b98d315fc89026ab1570af8`) from https://huggingface.co/nvidia/NV-Segment-CT, revision `afb51518689f71e6abb367ee6301b2cd0225c66a` |
| License | Code Apache-2.0, weights NVIDIA Open Model License |

```bash
git clone https://github.com/Project-MONAI/VISTA.git models/VISTA
git -C models/VISTA checkout d4a8fe0dbf5cb4b76c531fccca8e29c1e6f6ee45
hf download nvidia/NV-Segment-CT vista3d_pretrained_model/model_monai1.3.pt \
    --revision afb51518689f71e6abb367ee6301b2cd0225c66a --local-dir models/vista3d
pip install monai==1.3.2
```

The network runs on each cohort's own grid in float32. Fit the PCA with `scripts/fitting/fit.py`. The wrapper's defaults are the paper's settings.
