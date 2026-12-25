# VoxCor: Volumetric Features from Frozen 2D Vision Transformers for Multimodal Voxel Correspondence

**Guney Tombak, Ertunc Erdil, Falko Ensle, and Ender Konukoglu**

Biomedical Image Computing Group, Computer Vision Lab, ETH Zurich · Diagnostic and Interventional Radiology, University Hospital Zurich · The LOOP Zurich – Medical Research Center

[[Paper]](https://arxiv.org/abs/2605.13798) [[Code]](https://github.com/guneytombak/VoxCor)

<p align="center">
  <img src="assets/voxcor_pipeline.svg" alt="VoxCor pipeline" width="480">
</p>

VoxCor turns a frozen 2D Vision Transformer into a volumetric feature extractor for anatomical correspondence across subjects and modalities. It fits one linear projection per modality, in closed form, on a few paired volumes without annotations. Each new volume is then transformed on its own, and corresponding voxels are found by nearest-neighbor search in the shared feature space.

This repository contains the VoxCor code, the abdominal landmarks we annotated for the paper, and, in `reproducibility/`, the code, configurations, splits and numerical records of the experiments.

The code of the earlier version of the paper, which is the version currently on arXiv, is in the [`wpls`](https://github.com/guneytombak/VoxCor/tree/wpls) branch.

---

## Method Overview

**Fit phase** (once, on paired volumes with known or estimated correspondences):

1. A frozen 2D ViT encodes the sagittal, coronal and axial slices of each volume. The features of the three axes are combined at cubic cells.
2. A foreground mask from MIND-SSC keeps the cells inside the body.
3. Corresponding cells of the paired volumes give feature pairs. Aligned volumes pair by array position. Other volumes pair through a displacement field from registration.
4. Regularized CCA gives one projection per modality to 24 channels, in closed form, with shrinkage γ = 0.1.

**Transform phase** (any new volume of either modality, no partner needed):

1. The triplanar features of every voxel are centered and projected with the projection of that modality. The result is a 24-channel feature volume.
2. Correspondences are found by Euclidean nearest-neighbor search between feature volumes.

We do not distribute fitted projections, because that needs the permission of the data providers. The examples show how to fit your own.

---

## Installation

The code was tested with Python 3.12.12 on an NVIDIA RTX A6000.

```bash
git clone https://github.com/guneytombak/VoxCor.git
cd VoxCor
pip install -r requirements.txt
```

The pinned versions are those of the environment used for the paper. The default PyTorch 2.12.1 build on PyPI is for CUDA 13.0. The paper used the build for CUDA 12.6, which can be installed before the requirements:

```bash
pip install torch==2.12.1 --index-url https://download.pytorch.org/whl/cu126
```

On a GPU, Curia-B and DINOv3-L run in bfloat16 with the flash attention kernel, as in the paper. The projection and the output are float32. On a CPU, everything runs in float32.

### Encoders

The 2D encoders are not redistributed. Place them in `models/` at the repository root. Git ignores this folder.

```bash
mkdir -p models

# Curia-B: gated on Hugging Face under the research-only RAIL-M license.
# Accept the license on https://huggingface.co/raidium/curia, log in with `hf auth login`,
# then download the snapshot used in the paper (9657dc56).
hf download raidium/curia --local-dir models/curia
# model.safetensors of that snapshot has this sha256:
# fbf59575cf2b7a780d51fde57c3dc6d99d85c0f99ed31147994d54aebf90df32
sha256sum models/curia/model.safetensors
# If models/curia is missing, the transformers library reports an invalid repo id.

# DINOv3-L: the code repository and the ViT-L/16 checkpoint distributed by Meta under the DINOv3 license.
# Request access at https://github.com/facebookresearch/dinov3.
git clone https://github.com/facebookresearch/dinov3.git models/dinov3
git -C models/dinov3 checkout ffb4bb89c6558ca3244655c25a3955d01788b732
mkdir -p models/dinov3/ckpts
# Place dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth in models/dinov3/ckpts/
```

Curia-B may be used for research only, under its own license. This repository's license does not cover it.

---

## Datasets

The images are not redistributed. Download each cohort from its provider. The paper gives the references. `reproducibility/README.md` explains how to prepare them.

| Cohort | Modalities | Used for |
| --- | --- | --- |
| AbdomenMRCT (Learn2Reg) | MR, CT | fitting, landmark localization, linear segmentation, registration |
| AMOS22 | MR, CT | landmark localization with our manual landmarks, linear segmentation |
| HCP | T1w, T2w | fitting, linear segmentation, registration |
| Cam-CAN | T1w, T2w | fitting, linear segmentation, registration |
| AFIDs-HCP, AFIDs-HCP stripped | T1w, T2w | fitting, landmark localization |
| BraTS-Reg | T1w, T2w | landmark localization |
| BraTS 2023 with L2SAL labels | T1w, T2w | linear segmentation |

The HCP and AFIDs-HCP subject lists are available from the authors on request. So is the table that maps the Cam-CAN cohort indices to subject ids, for researchers with Cam-CAN access.

---

## Usage

```python
import voxcor

# 1. A frozen 2D encoder. Curia-B needs the axis codes of the arrays.
encoder = voxcor.CuriaB("models/curia", axcodes="RAS")
# encoder = voxcor.DINOv3L(
#     "models/dinov3",
#     "models/dinov3/ckpts/dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth",
# )

# 2. Fitting pairs: intensity-normalized volumes (X, Y, Z) of one subject and their correspondence.
#    displacement: (X, Y, Z, 3) in voxels on the fixed grid, from fixed to moving.
#    Use None when both volumes are aligned.
pairs = [
    voxcor.Pair(
        voxcor.normalize(mr, "MR", "abdomen"),
        voxcor.normalize(ct, "CT", "abdomen"),
        displacement=u,
    )
    for mr, ct, u in fitting_subjects
]

# 3. Fit and save. The paper uses scale 6 for the abdomen and 4 for the brain.
model = voxcor.VoxCor(encoder, scale=6).fit(pairs)
model.save_pt("projection.pt")

# 4. Transform new volumes. The side name selects the projection:
#    "fixed" for MR or T1w, "moving" for CT or T2w.
#    For aligned brain pairs, the names only tell the two projections apart.
model = voxcor.VoxCor.load_pt("projection.pt", encoder)
z_mr = model.transform(voxcor.normalize(new_mr, "MR", "abdomen"), "fixed")  # (24, X, Y, Z)
z_ct = model.transform(voxcor.normalize(new_ct, "CT", "abdomen"), "moving")

# 5. For each query voxel of the MR, the CT voxel with the closest features.
matches = voxcor.match(z_mr, z_ct, query_points)  # (N, 3) voxel coordinates
```

- **Intensity presets.** `voxcor.normalize(volume, modality, preset)` takes a resampled volume. The `"abdomen"` preset maps MR to [0, 1] between its 0th and 97th percentiles and CT through the window [-150, 250] HU. The `"brain"` preset maps T1w and T2w between their 1st and 99th percentiles. MR volumes should be bias-corrected with N4.
- **Fitting mask.** By default, only cells inside the MIND-SSC foreground of both volumes enter the fit (`voxcor.foreground_mask`).
- **Other encoders.** Any 2D encoder that maps slices (B, H, W) to patch tokens (B, H/p, W/p, C) can be used. Implement `voxcor.Encoder2D` and register it with `voxcor.register_encoder`. The eight further encoders of the paper are in `reproducibility/src/model/encoders/`.

### Examples

`examples/synthetic.py` builds a synthetic pair and a small random encoder. The whole fit, transform and matching path runs in seconds on a CPU, without any download.

```bash
pytest examples
```

### Reproducing the experiments

`reproducibility/README.md` explains how to prepare the data, fit the projections and run landmark localization, linear segmentation and registration.

---

## Supported Encoders

| Key | Encoder | Variant used |
| --- | --- | --- |
| `curia-b` | Curia-B | ViT-B/16, Hugging Face `raidium/curia` |
| `dinov3-l` | DINOv3 | ViT-L/16 |

---

## Landmarks

`landmarks/` holds the 22 abdominal landmarks we placed on AbdomenMRCT (Learn2Reg) and AMOS22. There is one table per cohort, in the coordinates of the public images, with a visibility flag. The folder README gives the definitions and the annotation procedure. The annotations were curated by radiologist Falko Ensle. They are licensed under CC BY 4.0 (see `landmarks/LICENSE`).

---

## Numerical records

`reproducibility/records/` holds every number the paper displays or cites. Its README maps each figure and table to its rows. The records are licensed under CC BY 4.0 (see `reproducibility/records/LICENSE`).

---

## Citation

If you use VoxCor, please cite our paper: [arXiv:2605.13798](https://arxiv.org/abs/2605.13798)

```bibtex
@misc{tombak2026voxcor,
      title={VoxCor: Training-Free Volumetric Features for Multimodal Voxel Correspondence},
      author={Guney Tombak and Ertunc Erdil and Ender Konukoglu},
      year={2026},
      eprint={2605.13798},
      archivePrefix={arXiv},
      primaryClass={cs.CV},
      url={https://arxiv.org/abs/2605.13798},
}
```

## Third-Party Methods

If you use the registration components (GICA, ConvexAdam) or the MIND-SSC descriptor, please also cite the original works. The files adapted from ConvexAdam are listed in `reproducibility/README.md`. MIND-SSC is our own implementation in `voxcor/mask.py`. The compared descriptors are not included. Their wrappers load the upstream code from clones in `models/`.

### ConvexAdam

```bibtex
@article{siebert2024convexadam,
  title     = {ConvexAdam: Self-Configuring Dual-Optimization-Based 3D Multitask Medical Image Registration},
  author    = {Siebert, Hanna and Gro{\ss}br{\"o}hmer, Christoph and Hansen, Lasse and Heinrich, Mattias P.},
  journal   = {IEEE Transactions on Medical Imaging},
  volume    = {44},
  number    = {2},
  pages     = {738--748},
  year      = {2025},
  doi       = {10.1109/TMI.2024.3462248}
}
```

### MIND

```bibtex
@inproceedings{heinrich2013ssc,
  title     = {Towards Realtime Multimodal Fusion for Image-Guided Interventions Using Self-Similarities},
  author    = {Heinrich, Mattias P. and Jenkinson, Mark and Papie{\.z}, Bart{\l}omiej W. and Brady, Michael and Schnabel, Julia A.},
  booktitle = {Medical Image Computing and Computer-Assisted Intervention -- MICCAI 2013},
  series    = {Lecture Notes in Computer Science},
  volume    = {8149},
  pages     = {187--194},
  year      = {2013},
  publisher = {Springer},
  doi       = {10.1007/978-3-642-40811-3_24}
}
```

---

## License

The code is licensed under the MIT License (see [LICENSE](LICENSE)). The landmark annotations in `landmarks/` and the numerical records in `reproducibility/records/` are licensed under CC BY 4.0 (see the LICENSE file in each folder). The files adapted from ConvexAdam stay under the Apache License 2.0 (see `reproducibility/src/registration/elastic/LICENSE-ConvexAdam`). Repositories and checkpoints in `models/` are subject to their own licenses.

---

## Acknowledgements

We acknowledge The LOOP Zurich – Medical Research Center, Zurich, Switzerland, the Georg and Bertha Schwyzer-Winiker Foundation, and Innovationspool USZ for financial support for this project.
