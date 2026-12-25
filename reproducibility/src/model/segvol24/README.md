# SegVol-24

SegVol-24 takes the 768-channel image-encoder tokens of SegVol (arXiv:2311.13385) and reduces them to 24 channels by a PCA over both modalities (Section 3.2, Appendix B.5). This folder holds the wrapper. The encoder is built by the repository's own builder.

| | |
| --- | --- |
| Repository | https://github.com/BAAI-DCAI/SegVol |
| Commit | `main` @ `5768c9795794a327a2629ce7f137ab03d5ea8378` |
| Checkpoint | `SegVol_v1.pth` (sha256 `b751dc95f1a0c0c6086c1e6fa7f8a17bbb87635e5226e15f5d156fbd364dbb85`) from the Google Drive link in the repository's README |
| License | MIT |

```bash
git clone https://github.com/BAAI-DCAI/SegVol.git models/segvol
git -C models/segvol checkout 5768c9795794a327a2629ce7f137ab03d5ea8378
# download SegVol_v1.pth from the link in models/segvol/README.md to models/segvol/SegVol_v1.pth
pip install monai==1.3.2 torchvision==0.27.1
```

The encoder runs on each cohort's own grid, in sliding windows of 32 x 256 x 256 voxels. The 32-voxel axis lies along the inferior-superior axis. Fit the PCA with `scripts/fitting/fit.py`. The wrapper's defaults are the paper's settings.
