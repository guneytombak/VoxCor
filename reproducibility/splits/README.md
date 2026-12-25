# Splits

There is one file per cohort. Each file lists the cases of every role, by the case ids of the public releases. The volumes are not included. `scripts/data/prepare.py` brings the released files to the evaluation grid.

| File | Cohort | Case id |
| --- | --- | --- |
| `abdomenmrct.csv` | AbdomenMRCT (Learn2Reg) | one image, e.g. `img0002_tcia_CT`, of subject `img0002` |
| `amos22.csv` | AMOS22 | the AMOS22 case, e.g. `amos_0517` |
| `hcp.csv` (on request) | HCP | the HCP subject |
| `camcan.csv` | Cam-CAN | the cohort index |
| `afids_hcp.csv` (on request) | AFIDs-HCP and AFIDs-HCP stripped | the subject |
| `bratsreg.csv` | BraTS-Reg | one visit, e.g. `BraTSReg_001_00_0000`, of the patient in `subject` |
| `brats2023_l2sal.csv` | BraTS 2023 (L2SAL subset) | the BraTS case, e.g. `BraTS-GLI-01203-000` |

The case ids of `abdomenmrct.csv` and `amos22.csv` match the landmark tables in `landmarks/`.

Cam-CAN cases are given by their index in the cohort. The table from index to subject is available from the authors on request, to researchers with Cam-CAN access.

The HCP and AFIDs-HCP lists name HCP subjects, so they are not included. Both are available from the authors on request. AFIDs-HCP uses 26 of the 30 HCP subjects of the AFIDs release. Of the other four, two belong to our HCP cohort and two lack the preprocessed structural images in our source.

## Columns

| Column | Meaning |
| --- | --- |
| `case_id` | The case, as named above. |
| `subject` | The person. On AMOS22 an anonymous number groups the cases of one person (`g001`, `g002`, …). In the AMOS22 test set, 27 MR volumes come from 25 persons and 282 CT volumes from 266. |
| `modality` | MR or CT for the abdomen, T1w or T2w for the brain. There is one row per case, modality and role. |
| `fold` | The fold of a linear segmentation role: `1`–`4` on AbdomenMRCT and `1`–`3` on HCP and Cam-CAN. `amos22` marks the AbdomenMRCT split whose linear segmentation model is transferred to AMOS22. Empty where all folds share a role. |
| `role` | See Roles. |
| `block` | AFIDs-HCP: the block of two test subjects. Landmark pairs between different subjects are formed within a block. HCP and Cam-CAN: the registration pair of a test or search subject, written `a-b` with the two cohort indices, smaller first. Each pair is registered in both directions, and the bootstrap resamples these pairs. |
| `visit` | BraTS-Reg only: `pre` (pre-operative) or `follow-up`. |

## Roles

| Role | Meaning |
| --- | --- |
| `fit` | The volumes the projections are fitted on: 8 unlabeled MR–CT pairs on AbdomenMRCT, 12 subjects on HCP and on Cam-CAN, and 6 subjects on AFIDs-HCP. Both AFIDs-HCP projections use the same 6. |
| `fit_transfer` | Cam-CAN only. The projections fitted on Cam-CAN and evaluated on AFIDs-HCP stripped use 6 of the 12 `fit` subjects, drawn at random with a fixed seed. Every method uses the same 6. These subjects appear under both `fit` and `fit_transfer`. |
| `train`, `val` | Training and validation of the linear segmentation model, per fold. |
| `test` | The evaluation cases. AbdomenMRCT: the 8 labeled subjects. Each is tested by one fold in linear segmentation and used for landmark localization and registration (MR fixed, CT moving). HCP and Cam-CAN: the 12 test subjects. Registration uses the pairs in `block`, in both directions (T2w fixed, T1w moving). AMOS22: all 27 MR and 282 CT test volumes, for linear segmentation. AFIDs-HCP: 20 subjects. BraTS-Reg: 100 patients. BraTS 2023: 12 subjects. |
| `landmark_test` | AMOS22 only: the 10 MR and 10 CT volumes with manual landmarks, drawn from the test set. |
| `search` | The held-out cases on which the registration settings are searched. On AbdomenMRCT these are, per fold, the 6 labeled pairs that the fold does not test. On HCP and Cam-CAN they are 6 subjects. |

Within a role, the cases appear in the order in which the analyses use them.
