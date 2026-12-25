# Anatomix

Anatomix gives 16 features per voxel from a pretrained 3D U-Net (arXiv:2411.02372, Section 3.2). This folder holds the wrapper. The network is imported from the clone.

| | |
| --- | --- |
| Repository | https://github.com/neel-dey/anatomix |
| Commit | `main` @ `33bc38ab90408ce3c0bfaeaae252399943bc8fd7` |
| Checkpoints | `model-weights/anatomix.pth` (sha256 `1365d7b6e44d3d9b8b5e69f1b04dba1d6dd74920ae432aa4e53632f217aad1b9`) and `model-weights/anatomix+brains.pth` (sha256 `1821cc4dc045c466ac7756ef1c8051cfc073a530587587964f43723878296506`), both in the repository |
| License | MIT |

```bash
git clone https://github.com/neel-dey/anatomix.git models/anatomix
git -C models/anatomix checkout 33bc38ab90408ce3c0bfaeaae252399943bc8fd7
pip install monai==1.3.2 scikit-learn==1.9.0
```

The abdominal checkpoint is used for MR and CT. The brain checkpoint is used for T1w and T2w. The wrapper's defaults are the paper's settings (Appendix B.5).
