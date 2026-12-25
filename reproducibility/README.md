# Reproducing the experiments

This folder holds the code, configurations, dataset splits and numerical records of the paper's experiments. Run every command below from this folder.

```bash
cd reproducibility
```

| Folder | Contents |
| --- | --- |
| `config/` | YAML configurations: `data/`, `fitting/`, `landmark/`, `segmentation/`, `registration/`, `compute/` |
| `scripts/` | one entry point per task |
| `src/` | cohort loaders, descriptors, evaluation code and `statistics.py` |
| `splits/` | the cases of each cohort and their roles |
| `records/` | every value the paper displays or cites |

### Configuration files

Every script takes one YAML file. The file is a single mapping with two reserved keys:

- `__output_dir__`: the folder where each experiment writes its outputs.
- `__otherwise__`: default values that every experiment inherits.

Every other key is an experiment, which overrides the defaults. The string `"__none__"` is read as `None`.

The order of work is: prepare the data, fit the projections, then run any of the three evaluations. The evaluations read the projections from `outputs/fitting/<cohort>/<experiment>/projection.pt`.

## Data

The images are not part of this repository. Download each cohort from its provider and bring it to the evaluation grid in three steps. Appendices A.1 and B.1 of the paper describe the cohorts and the preprocessing.

| Name | Cohort | Released files used | Evaluation grid |
| --- | --- | --- | --- |
| `abdomenmrct` | AbdomenMRCT | Learn2Reg abdominal MR-CT task: images and organ labels | 192 x 160 x 192 at 2 mm |
| `amos22` | AMOS22 | images and the 15-organ labels | 192 x 160 x 192 at 2 mm |
| `hcp` | HCP | `T1w_` and `T2w_acpc_dc_restore_brain`, mask `brainmask_fs` | 256 x 256 x 256 at 0.7 mm |
| `camcan` | Cam-CAN | T1w and T2w volumes, one brain mask per modality | 256 x 256 x 256 at 0.7 mm |
| `brats2023_l2sal` | BraTS 2023, L2SAL subset | `t1n` and `t2w`, the L2SAL labels | 272 x 256 x 256 at 0.7 mm |
| `afids_hcp` | AFIDs-HCP | HCP `T1w_` and `T2w_acpc_dc_restore`, AFIDs ground truth | 311 x 260 x 260 at 0.7 mm |
| `afids_hcp_stripped` | AFIDs-HCP stripped | HCP `T1w_` and `T2w_acpc_dc_restore_brain`, mask `brainmask_fs` | 311 x 260 x 260 at 0.7 mm |
| `bratsreg` | BraTS-Reg | `t1`, `t2` and the landmark files of the training release | 320 x 256 x 256 at 0.7 mm |

### 1. Arrange the released files

Copy or link the files to one source folder per cohort, named by the case ids in `splits/`. The subject lists of HCP and AFIDs-HCP are available from the authors on request. You can also write `splits/hcp.csv` and `splits/afids_hcp.csv` with your own subjects.

```
<source>/volumes/<case_id>.nii.gz          # abdomenmrct, amos22
<source>/volumes/<case_id>_T1w.nii.gz      # brain cohorts, and _T2w
<source>/labels/<case_id>.nii.gz           # abdomenmrct, amos22, hcp, camcan, brats2023_l2sal
<source>/synthseg/<case_id>.nii.gz         # brats2023_l2sal
<source>/masks/<case_id>_T1w.nii.gz        # hcp, camcan, afids_hcp, afids_hcp_stripped, and _T2w
<source>/stripped/<case_id>_T1w.nii.gz     # afids_hcp: the skull-stripped volumes, and _T2w
```

Label maps must be on the grid of the released volumes. Cases used only for fitting need none.

- **HCP and Cam-CAN:** run SynthSeg on the skull-stripped T1w volume. Resample its output to the grid of that volume by nearest neighbor.
- **BraTS 2023:** `synthseg/` holds the SynthSeg labels of the `t1n` volume, made in the same way. `labels/` holds the L2SAL labels. Register the L2SAL T1 volume to the `t1n` volume with an affine transform and resample its labels by nearest neighbor.

### 2. Prepare the volumes

```bash
python scripts/data/prepare.py camcan --source <source>
```

The results go to the `root` folder of `config/data/camcan.yaml`. The preprocessing settings are in `config/data/preparation.yaml`.

### 3. Collect the landmarks

The landmarks of AbdomenMRCT and AMOS22 are in `landmarks/`. For AFIDs-HCP and BraTS-Reg, collect the released files in one table:

```bash
python scripts/data/landmark_table.py afids_hcp --source <folder with the ground-truth .fcsv files>
python scripts/data/landmark_table.py bratsreg --source <folder with the _landmarks.csv files>
```

### Load a case

```python
from src.data import get_dataset

dataset = get_dataset("camcan")
case = dataset.cases("test")[0]
item = dataset.load(case["case_id"], "T1w")    # volume, labels, spacing, axcodes, affine
```

On the landmark cohorts, `item["landmarks"]` holds voxel coordinates of the loaded array.

## Fitting the projections

One script fits every projection, with one configuration per cohort. The first command computes the abdominal displacement fields of Appendix A.6.

```bash
python scripts/registration/fitting_correspondences.py \
    config/registration/abdomenmrct_fitting_correspondences.yaml
python scripts/fitting/fit.py config/fitting/abdomenmrct.yaml
python scripts/fitting/fit.py config/fitting/hcp.yaml
python scripts/fitting/fit.py config/fitting/camcan.yaml
python scripts/fitting/fit.py config/fitting/afids_hcp.yaml
python scripts/fitting/fit.py config/fitting/afids_hcp_stripped.yaml
```

Each experiment writes `outputs/fitting/<cohort>/<experiment>/projection.pt`, the file that the landmark, segmentation and registration configurations name. Next to it are `config.json` with the resolved settings and `fit_cases.txt` with the fixed and moving case of every fitted pair. A failing experiment writes `fit_error.txt` and does not stop the others. The same configurations also fit PCA-24, InfoNCE-24, UAE-24, SegVol-24 and VISTA3D-24 and the encoder comparison.

### VoxCor

The experiments `curia_rcca24` and `dinov3_rcca24` fit rCCA-24 on the cases of split role `fit`. Abdominal pairs use the fields named in `displacements`. The experiments ending in `_transfer` fit on the six Cam-CAN subjects of role `fit_transfer`, for the transfer to AFIDs-HCP stripped.

### Members from one fit

The two rCCA-24 experiments also write `moments.pt`. An experiment with `from_moments` solves from that file without the data, so it runs after that experiment. As in Appendix C.4.2, all these members come from the moments of one fit. On AbdomenMRCT and AFIDs-HCP, with `<encoder>` either `curia` or `dinov3`, they are:

- the spectral family of Appendix A.4: `<encoder>_pls24`, `_plsc24`, `_cca24`, `_pcacca24` and `_procrustes24`
- the shrinkage grid: `<encoder>_rcca24_gamma_3e-3`, `_gamma_1e-2`, `_gamma_3e-2` and `_gamma_3e-1`
- single planes: `<encoder>_rcca24_axial`, `_coronal` and `_sagittal`
- the output widths of Figure C.10: `<encoder>_rcca_d8`, `_d16`, `_d48` and `_d72`, also on AFIDs-HCP stripped

### AbdomenMRCT controls

- Fitting-set size, Figure C.11: `<encoder>_rcca24_pairs2_s1` to `_pairs2_s4` each fit on two of the eight fitting subjects, listed in `subjects`. The `_pairs4_` and `_pairs6_` experiments fit on unions of two and three of these subsets.
- Correspondence controls, Appendix C.4.1: `<encoder>_rcca24_array_positions`, `_translation` and `_noise025a` to `_noise100b` refit with the fields of `scripts/registration/correspondence_controls.py`.

### Uncompressed features and blank input

- `get_descriptor({"name": "raw", ...})` gives the triplanar features with no projection, for Table C.4. It returns a source of channel blocks, `block(c0, c1)`, because the whole field does not fit in memory.
- `BlankInput(descriptor)` wraps a fitted VoxCor descriptor. It returns the features of a constant volume on the given volume's grid, for Appendix B.3 and C.5.2.

## Compared descriptors

Every descriptor the paper compares with VoxCor has a folder in `src/model/` (Section 3.2, Appendix B.5). The folder holds the wrapper and a README with the upstream repository, commit, checkpoint, license and install lines. No upstream code is included. The wrappers import it from the clones in `models/`, and their defaults are the paper's settings.

| Name | Descriptor | Channels | Fitted |
| --- | --- | --- | --- |
| `mindssc` | MIND-SSC | 12 | no |
| `anatomix` | Anatomix | 16 | no |
| `anatomix_mindssc` | Anatomix + MIND-SSC | 28 | no |
| `uae24` | UAE-M embeddings, PCA to 24 | 24 | PCA |
| `segvol24` | SegVol encoder tokens, PCA to 24 | 24 | PCA |
| `vista3d24` | VISTA3D class-branch features, PCA to 24 | 24 | PCA |
| `pca24` | VoxCor triplanar features, PCA to 24 | 24 | PCA |
| `infonce24` | VoxCor triplanar features, InfoNCE maps to 24 | 24 | InfoNCE |

`src.model.get_descriptor` builds each descriptor from a `descriptor` block of a configuration. `scripts/fitting/fit.py` fits the PCA and InfoNCE maps. UAE-24 needs its own environment, described in `src/model/uae24/README.md`.

The further encoders of the encoder comparison are in `src/model/encoders/`, one folder per upstream repository. Configurations name them like Curia-B and DINOv3-L.

Each compared descriptor needs the packages named in its own README.

## Landmark localization

For each query landmark, the nearest target voxel in descriptor space is the prediction, and its distance in mm from the reference landmark is the error. The protocol is in Section 3.3 and Appendix B.3 of the paper, the statistics in Section 3.8 and Appendix B.7.

| File | Content |
| --- | --- |
| `src/landmarking/landmark_matcher.py` | Matching and the identity reference |
| `src/landmarking/evaluation.py` | Volumes, pairs, transformed targets, summaries |
| `src/statistics.py` | Statistics and intervals, shared by all tasks |
| `scripts/landmarking/evaluate_landmarks.py` | Entry point, one cohort per config |
| `config/landmark/<cohort>.yaml` | Main results per cohort |
| `config/landmark/<study>/<cohort>.yaml` | Appendix studies |

### Running

Fit the projections with `scripts/fitting/`, then run a config:

```
python scripts/landmarking/evaluate_landmarks.py config/landmark/abdomenmrct.yaml
```

Each descriptor writes `errors_<level>.csv`, one row per pair and landmark, and `summary_<level>.csv`, the estimate and 95 % interval per category and statistic. Paired differences (`__paired__`) and changes from the untransformed target (`__change__`) go to `paired_*.csv` and `change_*.csv`. Run UAE-24 in its own environment with `--only uae24`.

### Appendix studies

- `spectral`: spectral objectives, shrinkage values and single planes (Figure C.9).
- `width`: 8 to 72 output channels, each minus rCCA-24.
- `fitting_set_size`: fits on 2, 4 and 6 of the 8 fitting pairs (Figure C.11). Entries `_pairs<n>_s1` to `_s4` are the subsets A to D for 2 pairs, A∪B, A∪C, B∪D, C∪D for 4, and A∪B∪C, A∪B∪D, A∪C∪D, B∪C∪D for 6.
- `correspondence_controls`: fits with other correspondences (Figure C.8).
- `raw`: the uncompressed encoder features (Table C.4). `keep_features: false` streams them a block of channels at a time. Use a GPU.
- `blank_input`: blank query and target images (Figure C.13). `ties: true` adds the errors of the centroid, best and worst tied voxel.
- `encoders`: SAM 3 and V-JEPA 2.1 (Figure C.12).

### Transformed targets

A re-run does not give the paper's transformed targets because each transform is seeded by the cohort and volume names, which differ from the identifiers of the paper's run.

## Linear segmentation

One linear layer predicts the class of every voxel from its descriptor. One layer is trained per descriptor, fold and training modality, and tested on both modalities. Section 3.4 and Appendix B.2 of the paper describe the training and the scores.

| Configuration | Layers trained on | Tested on |
| --- | --- | --- |
| `abdomenmrct.yaml` | AbdomenMRCT, 4 folds | AbdomenMRCT, the held-out pairs of each fold |
| `amos22.yaml` | AbdomenMRCT | AMOS22 |
| `hcp.yaml` | HCP, 3 folds | HCP, Cam-CAN, BraTS 2023 |
| `camcan.yaml` | Cam-CAN, 3 folds | Cam-CAN, HCP, BraTS 2023 |

Fit the projections first. Then run all descriptors of a configuration, or only some of them:

```bash
python scripts/segmentation/linear_segmentation.py config/segmentation/abdomenmrct.yaml
python scripts/segmentation/linear_segmentation.py config/segmentation/abdomenmrct.yaml --only curia_rcca24
```

UAE-24 needs its own environment, so run it separately with `--only uae24`. An interrupted run continues with the missing layers. To leave out a test cohort, remove its entry under `test`.

Each experiment writes to its own output folder:

- `layers/`: the trained layers.
- `volume_scores.csv`: the Dice of every layer and test volume.
- `subject_scores.csv`: the Dice of every test subject.
- `summary.csv`: the mean Dice of each direction, D_same and D_cross, with 95 % intervals.

Paired differences between two descriptors go to `paired_<a>_minus_<b>.csv`. They are computed once both descriptors have scores.

The Dice is the mean over the foreground classes present in the reference. No organ is treated as absent because of the crop. On BraTS 2023, voxels of the lesion and of the ventral diencephalon are not scored.

The training settings are in `config/segmentation/training.yaml`. Retraining gives slightly different layers, because GPU computations are not fully deterministic.

### Blank input

This control applies the trained layers to volumes without image content (Appendix C.5.2, Figure C.13 B and D). It trains nothing. Run `curia_rcca24` and `dinov3_rcca24` of `abdomenmrct.yaml` and `hcp.yaml` first.

```bash
python scripts/segmentation/blank_input.py config/segmentation/blank_input.yaml
```

The outputs are the same three score files, without D_same and D_cross.

## Deformable registration

GMR and GICA register the pairs of `splits/<cohort>.csv` with each descriptor (Section 3.5, Appendix B). Each `config/registration/<cohort>.yaml` holds one experiment per descriptor. The outputs go to `outputs/registration/<cohort>/<experiment>/`.

### GMR

```bash
python scripts/registration/gmr.py config/registration/hcp.yaml --only curia_rcca24
```

This writes the scores per test pair to `gmr_test.csv` and their means to `gmr_summary.csv`.

### GICA and ConvexAdam

```bash
python scripts/registration/gica.py config/registration/abdomenmrct.yaml --stage search --only curia_rcca24
python scripts/registration/gica.py config/registration/abdomenmrct.yaml --stage select --only curia_rcca24
python scripts/registration/gica.py config/registration/abdomenmrct.yaml --stage test --only curia_rcca24
```

- `search` scores the drawn configurations on the search pairs. It writes `search_gica.csv` and `search_ca.csv`.
- `select` writes the best setting to `selected.yaml`.
- `test` runs the selected and the default setting on the test pairs. It writes `test.csv` and `summary.csv`.

Without a `selected.yaml`, `test` uses the paper's settings under `selected` in the configuration.

### Paired differences

`__paired__` lists the paper's comparisons. Each gives `gmr_paired_<a>_minus_<b>.csv` or `gica_paired_<a>_minus_<b>.csv` in `outputs/registration/<cohort>/`. `--only` runs some experiments, for example UAE-24 in its own environment. The comparisons then read the other side's existing results.

### Fitting correspondences

The AbdomenMRCT fit uses MR-CT correspondences from GICA with MIND-SSC (Appendix A.6):

```bash
python scripts/registration/fitting_correspondences.py config/registration/abdomenmrct_fitting_correspondences.yaml
```

This writes `outputs/registration/abdomenmrct/fit/<MR case id>.npy`, the displacement u on the MR grid in voxels. MR voxel p matches CT voxel p + u(p). `bandslice.csv` and `timing.csv` hold the BandSlice transform, the time and the peak GPU memory of each pair.

The controls of Appendix C.4.1 replace these fields:

```bash
python scripts/registration/correspondence_controls.py config/registration/abdomenmrct_correspondence_controls.yaml
```

Each control goes to `outputs/registration/abdomenmrct/fit_<control>/`. `noise.csv` lists the seed and the noise scale of each noise control.

On the labeled pairs, in both directions, the same registration gives the same-subject reference of Appendix C.4.1. The second command writes the landmark errors and their summary to `outputs/registration/abdomenmrct/labeled/`.

```bash
python scripts/registration/fitting_correspondences.py config/registration/abdomenmrct_labeled_correspondences.yaml
python scripts/registration/correspondence_reference.py config/registration/abdomenmrct_labeled_correspondences.yaml
```

### Third-party code

| File | Origin | License |
| --- | --- | --- |
| `src/registration/elastic/convex_adam.py` | ConvexAdam, https://github.com/multimodallearning/convexAdam (upstream reference version: commit b229e52e44b1), modified | Apache License 2.0 |
| `src/registration/elastic/utils.py` | ConvexAdam, https://github.com/multimodallearning/convexAdam (upstream reference version: commit b229e52e44b1), modified | Apache License 2.0 |
| `src/registration/elastic/LICENSE-ConvexAdam` | the license file of ConvexAdam, unchanged | Apache License 2.0 |

Each adapted file states its origin, that it was modified, and its license in its header.

## Compute measurements

```bash
python scripts/compute/benchmark.py config/compute/benchmark.yaml
```

This measures the time and memory of rCCA-24 on one GPU for Table 1 and Table C.5: fitting, transform and correspondence generation. Every stage runs in its own process. The run tables and `summary.csv` go to `outputs/compute`. The script's docstring defines each value. The paper's correspondence time includes comparing every field with a reference folder, which `correspondences.reference` names. Timings depend on the hardware and the load of the node.

## Splits and records

`splits/README.md` describes the split files and their columns. `records/README.md` maps each figure and table of the paper to its rows in `records/`.
