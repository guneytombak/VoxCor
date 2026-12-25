# Numerical records

This folder holds every number that the paper shows in a figure or table or cites in its text, and the values that the text describes without printing them, such as an interval that includes zero. Each row is one estimate. A value that appears in several places usually has one row, and `shown_in` lists all its places. Some values have more than one row with the same estimate, which can differ in the last stored digits. The 144 foreground Dice values of registration that Table C.3 prints and Figure 7 shows with an interval have one row for the table, without the interval, and one for the figure, with it. The values of `blank_input_control.csv` for original images, original input and the identity reference are also in `landmark_localization.csv` or `linear_segmentation.csv`. Four landmark values have one row without a transformation level and one with `untransformed`. The folder is also the paper's supplementary material. The records are licensed under CC BY 4.0 (see `LICENSE`).

## Files

| File | Contents |
| --- | --- |
| `landmark_localization.csv` | Landmark localization errors for every cohort, transformation, method and encoder, as medmeans and as mean landmark errors |
| `landmark_localization_paired.csv` | Paired differences and change contrasts of landmark localization errors |
| `linear_segmentation.csv` | Linear segmentation Dice per direction, and the pooled D_same and D_cross |
| `linear_segmentation_paired.csv` | Paired differences of linear segmentation Dice, per direction and pooled: rCCA-24 minus PCA-24, and Curia-B minus DINOv3-L |
| `registration.csv` | GMR and GICA registration: foreground Dice, HD95, SDlogJ, failed test pairs, test pairs with an infinite HD95 and paired differences, and for GICA the standard deviations of Dice, HD95 and SDlogJ over pairs |
| `blank_input_control.csv` | The blank-input control, for landmark localization and linear segmentation |
| `similarity.csv` | The numbers printed in the feature distance field figures |
| `fitting_set_size.csv` | Fitting-set size on AbdomenMRCT: single fitting subsets and their means |
| `output_width.csv` | Output width: rCCA with d channels minus rCCA with 24 channels |
| `compute.csv` | Computational cost of fitting, transformation and correspondence generation |
| `method_checks.csv` | Numbers cited in the method description (reduced-precision features, the brain crop and the two-pass moment accumulation), the AMOS22 subjects and pairs in the training data of SegVol and VISTA3D, and the selection of the Figure 6 examples |

## Columns

| Column | Meaning |
| --- | --- |
| `cohort` | The evaluation cohort. `A -> B` means fitted (and for segmentation trained) on A and evaluated on B. |
| `encoder` | The encoder whose features were projected. Empty for other descriptors and for contrasts between encoders. |
| `method` | The fitting method or descriptor, as named in the paper. `A minus B` is a paired difference, and a filled `encoder` applies to both sides. |
| `setting` | The conditions that set the row apart, separated by `; `. See Settings. |
| `metric` | The quantity estimated. See Metrics. |
| `value` | The estimate at full precision. Signs are as printed. |
| `ci_low`, `ci_high` | The ends of the interval or range named in `interval`. Empty when the row has neither. |
| `interval` | `95% bootstrap`, `95% t interval`, or a minimum-to-maximum range over repetitions or volumes, each with its ends in `ci_low` and `ci_high`. In `compute.csv`, `one separate profiled run` marks a single measurement without a range. |
| `n` | The number of resampling units behind the interval. For a count, a mean without an interval or a standard deviation, the number of pairs, subjects or subject blocks it is taken over. In `compute.csv`, the number of repetitions, volumes or single measurements, as given under Metrics. |
| `unit` | For example `mm`, `Dice (fraction)`, `s` or `GiB`. Empty for unitless values such as SDlogJ. Some Dice differences are printed in percentage points, 100 times these values. |
| `shown_in` | Every place in the paper that shows or cites the value. `Figure N (component of a plotted value)` marks a value that the figure combines into a plotted one, such as one direction of a plotted D_cross. For a value that the text describes or points to without printing it, the section of that text. |
| `selection_id` | The identifier of the value in the paper's build. |

## Settings

- **Landmark categories** (Section 3.3): **SC** the same volume, **DS** different subject and same modality, **DM** same subject and different modality, **G** different subject and different modality. On BraTS-Reg all pairs are within one patient: **DM** different modalities in the same visit, **TS** the same modality across visits, **TM** different modalities across visits.
- **Target transformation** (Section 3.3): **untransformed**, **moderately transformed** or **strongly transformed**. Rows without a level use the untransformed target.
- **AMOS22 manual landmarks:** **MR -> CT** and **CT -> MR** give the query and target modality. **both directions** pools all directed pairs. **on-label points** are landmarks 8–16 and 19–22, which lie on organ labels, and **non-label points** are the others. Rows without a stratum use all points.
- **Restricted SegVol-24 view** (Appendix B.6): **subjects outside SegVol's released AMOS collection** keeps only AMOS22 subjects outside SegVol's training and test cases. A landmark pair counts only if both its scans lie in the view, which leaves 5 MR and 3 CT subjects and 30 of the 200 directed pairs.
- **Linear segmentation:** `I -> J` means trained on modality I and evaluated on modality J. **pooled same-modality directions** is D_same and **pooled cross-modal directions** is D_cross. **frozen projection and frozen linear segmentation model** marks transfer to another cohort with both parts kept from the source cohort.
- **Registration** (Section 3.5): **GMR** with stage **affine** or **spline**, and **GICA** with **BandSlice + ConvexAdam** or **ConvexAdam only**, each with **default settings** or **searched settings**. For SegVol-24 on HCP and Cam-CAN and for VISTA3D-24 on Cam-CAN, the search retained the BandSlice result alone, so the rows with **BandSlice + ConvexAdam** and **searched settings** give BandSlice without ConvexAdam (Section 4.3 and Appendix C.3).
- **Blank-input control** (Appendix C.5.2): **original images** or **blank images (query and target)** for landmarks, and **original input** or **blank input, unchanged linear segmentation model** for segmentation. With blank images the match is a tie over all voxels at the smallest distance. On AbdomenMRCT these are the voxels of one token cell. On AFIDs-HCP, whose grid has one axis of odd length, the resizing splits nearly every cell into two parts of 48 and 16 voxels, and a tie covers one such part. The reported match is the first tied voxel in search order. The medmean is also given at the minimum, maximum and centroid over the tied voxels.
- **Fitting-set size:** the number of fitting pairs and the subset (A to D and their unions).

## Metrics

Lower errors and higher Dice are better. Definitions: Sections 3.3 to 3.5 and 3.7.

- **medmean** (mm): per landmark, the median error over all pairs in which the landmark is valid in both volumes, then the mean over landmarks.
- **mean landmark error** (mm): the mean of all valid pair–landmark errors. It is the primary metric on BraTS-Reg and a supplementary metric on the other landmark cohorts, where Appendix C.1.1 refers to it.
- **foreground Dice**: the foreground macro-Dice of linear segmentation, at the best-validation iterate.
- **mean foreground Dice**: the registration Dice of the warped moving labels, averaged over test pairs.
- **standard deviation of foreground Dice, HD95 or SDlogJ over test pairs** (GICA only): the sample standard deviation of the per-pair values over the same test pairs as the mean. It describes the spread over pairs and is not an interval.
- **failed test pairs**: the number of test pairs whose registration fails under the criterion of Appendix B.4. A pair with an infinite HD95 is not a failure.
- **HD95** (mm): the 95th-percentile Hausdorff distance. `metric` names how infinite pairs enter the mean.
- **SDlogJ**: the standard deviation of the log Jacobian determinant, averaged over test pairs. It is zero for an affine transformation.
- **paired difference** (`A minus B`): the difference of two estimates on the same rows and resampling. A negative error difference or a positive Dice difference favors A. A contrast between encoders names an encoder on each side of `method`.
- **change contrast**: the difference of two changes between transformation levels, as written in `method`.
- **Training-data counts** (Appendix B.6 and Table C.2): how many AMOS22 manual-landmark subjects are in a model's training data, how many directed pairs have no training case on either side, and how many have both subjects in the restricted view.
- **largest factor between a method's localization error and its medmean**: for each example of Figure 6, the largest ratio, in either direction, over the 7 methods.
- **Compute** (Appendix C.6): only rows with `ci_low` and `ci_high` have a range.
  - Fitting was repeated 3 times (`n` = 3). The wall time and the build time are medians, and the peak memories are maxima over the 3 fits. The number of fitting correspondences is the same in all 3 fits.
  - The fitting phases (feature extraction, token pairing, moment accumulation and rCCA solve) come from one separate profiled run per encoder and cohort (`n` = 1).
  - Correspondence generation was repeated 3 times (`n` = 3). The times are medians, and the peak memories are maxima.
  - Transformation was timed on 4 volumes with 3 repetitions each, in one process per encoder and cohort. The time per volume, with or without the read, is the median of the four per-volume medians (`n` = 4). The range of the time with the read runs over these four medians. The peaks of allocated and reserved GPU memory are each the maximum over 4 volumes with 3 repetitions each (`n` = 4). The peak GPU device memory is one reading for the whole transformation process, including the model load and an untimed warm-up (`n` = 1). The peak host memory is one reading for the same process after the warm-up, over all timed transformations (`n` = 1). The load time of model and projection is a single measurement (`n` = 1).
  - The peak host memory at width 72 (Appendix C.4.3) has no `n`.

## Uncertainty

The intervals follow Section 3.8. The cohorts and their sizes are in Table B.1. The resampling unit, whose number is `n`, is:

- AbdomenMRCT landmarks: the 8 query subjects.
- AFIDs-HCP and AFIDs-HCP stripped landmarks: 10 blocks of two subjects.
- BraTS-Reg landmarks: the 100 patients.
- AMOS22 landmarks: the 10 MR and 10 CT query subjects, resampled within their direction (`10 + 10`, and `5 + 3` in the restricted SegVol-24 view). A row for one direction resamples only the 10 query subjects of that direction (`10`).
- Linear segmentation: test subjects or test pairs, as `n` gives. On AMOS22, D_same and D_cross use a bootstrap over subjects stratified by modality (`25 MR + 266 CT`).
- Registration: on AbdomenMRCT, the 8 test pairs, or the 4 fold blocks for paired differences, and 6 blocks of connected subjects on HCP and Cam-CAN.
- Fitting-set size: no interval.

## Feature distance fields

`similarity.csv` holds the numbers printed in the qualitative feature distance field figures, one row per method and example. `example` gives the category and pair type, `direction` the query and target modality, and `plane` the panel that prints the numbers.

- `error_mm`: the 3D localization error (mm) of the method's best match.
- `delta_min`, `delta_p10`: the minimum and the 10th percentile, over the target volume, of the descriptor distance to the query point. They set the color scale of the method's maps, so they compare positions within a map only. Empty where the figure prints no range.

## Figures and tables

Filter a file on `shown_in` to get the values of a figure or table. Figures and tables without numbers have no records.

| Figure or table | File | Rows | Metrics |
| --- | --- | --- | --- |
| Figure 3 | `landmark_localization.csv` | 52 | mean landmark error; medmean |
| Figure 3 | `linear_segmentation.csv` | 48 | D_cross |
| Figure 3 (component of a plotted value) | `linear_segmentation.csv` | 96 | foreground Dice |
| Figure 4 | `landmark_localization.csv` | 50 | mean landmark error; medmean |
| Figure 4 | `linear_segmentation.csv` | 24 | D_same |
| Figure 5 | `landmark_localization.csv` | 36 | medmean |
| Figure 5 | `linear_segmentation_paired.csv` | 16 | paired difference of D_cross; paired difference of D_same |
| Figure 5 (component of a plotted value) | `linear_segmentation.csv` | 64 | foreground Dice |
| Figure 6 | `similarity.csv` | 28 | localization error |
| Figure 7 | `registration.csv` | 144 | mean foreground Dice |
| Figure C.1 | `landmark_localization.csv` | 156 | medmean |
| Figure C.10 | `output_width.csv` | 24 | paired difference of medmeans |
| Figure C.11 | `fitting_set_size.csv` | 60 | medmean, mean over the 4 fitting subsets; medmean, one fitting subset |
| Figure C.11 | `landmark_localization.csv` | 4 | medmean |
| Figure C.12 | `landmark_localization.csv` | 22 | medmean |
| Figure C.13 | `blank_input_control.csv` | 84 | foreground Dice; medmean; medmean, centroid over the tied voxels; medmean, maximum over the tied voxels; medmean, minimum over the tied voxels |
| Figure C.14 | `similarity.csv` | 45 | localization error; delta range |
| Figure C.2 | `linear_segmentation.csv` | 96 | foreground Dice |
| Figure C.3 | `landmark_localization.csv` | 156 | medmean |
| Figure C.4 | `landmark_localization.csv` | 156 | medmean |
| Figure C.5 | `landmark_localization.csv` | 117 | mean landmark error |
| Figure C.6 | `landmark_localization.csv` | 111 | mean landmark error; medmean |
| Figure C.7 | `linear_segmentation.csv` | 288 | foreground Dice |
| Figure C.8 | `landmark_localization.csv` | 55 | medmean |
| Figure C.9 | `landmark_localization.csv` | 56 | medmean |
| Table 1 | `compute.csv` | 31 | correspondence generation peak GPU memory allocated; correspondence generation wall time; correspondence generation: summed registration time; fitting peak GPU memory allocated; fitting peak host memory; fitting wall time; model and projection load time; transformation peak GPU memory allocated; transformation peak host memory; transformation wall time per volume |
| Table C.1 | `landmark_localization_paired.csv` | 32 | change contrast of mean landmark errors; change contrast of medmeans; paired difference of mean landmark errors; paired difference of medmeans |
| Table C.2 | `landmark_localization.csv` | 39 | medmean |
| Table C.2 | `landmark_localization_paired.csv` | 45 | paired difference of medmeans |
| Table C.2 | `method_checks.csv` | 3 | subjects in the training data of the model |
| Table C.3 | `registration.csv` | 688 | HD95, mean over test pairs; HD95, mean over test pairs (infinite if any pair is infinite); HD95, mean over the finite test pairs; SDlogJ, mean over test pairs; mean foreground Dice; test pairs with an infinite HD95 |
| Table C.4 | `landmark_localization.csv` | 48 | medmean |
| Table C.5 | `compute.csv` | 74 | correspondence generation peak GPU device memory; correspondence generation peak GPU memory allocated; correspondence generation wall time; correspondence generation: summed registration time; fitting peak GPU device memory; fitting peak GPU memory allocated; fitting peak GPU memory reserved; fitting peak host memory; fitting wall time; fitting: encoder feature extraction time; fitting: model and component build time; fitting: moment accumulation time; fitting: rCCA solve time; fitting: token pairing time; model and projection load time; number of fitting correspondences; transformation peak GPU device memory; transformation peak GPU memory allocated; transformation peak GPU memory reserved; transformation peak host memory; transformation time per volume, excluding the read; transformation wall time per volume |

## Sections

The rows that support the text of a section. A row can also support a figure or table.

| Section | File | Rows | Metrics |
| --- | --- | --- | --- |
| Abstract | `landmark_localization.csv` | 4 | medmean |
| Section 4.1 | `landmark_localization.csv` | 17 | medmean |
| Section 4.1 | `landmark_localization_paired.csv` | 6 | paired difference of medmeans |
| Section 4.1 | `linear_segmentation.csv` | 18 | D_cross; D_same |
| Section 4.1 | `linear_segmentation_paired.csv` | 6 | paired difference of D_cross; paired difference of D_same |
| Section 4.2 | `landmark_localization.csv` | 28 | mean landmark error; medmean |
| Section 4.2 | `landmark_localization_paired.csv` | 8 | paired difference of mean landmark errors; paired difference of medmeans |
| Section 4.2 | `linear_segmentation.csv` | 20 | D_cross; D_same |
| Section 4.2 | `linear_segmentation_paired.csv` | 2 | paired difference of D_cross |
| Section 4.3 | `registration.csv` | 26 | mean foreground Dice; paired difference of foreground Dice |
| Section 4.4 | `blank_input_control.csv` | 11 | foreground Dice, largest with blank input over every direction and both encoders; foreground Dice, smallest with original input over every direction and both encoders; medmean |
| Section 4.4 | `fitting_set_size.csv` | 2 | medmean, mean over the 4 fitting subsets |
| Section 4.4 | `landmark_localization.csv` | 50 | mean landmark error; medmean |
| Section 4.4 | `landmark_localization_paired.csv` | 5 | paired difference of mean landmark errors; paired difference of medmeans |
| Section 4.4 | `linear_segmentation.csv` | 4 | D_cross |
| Section 4.5 | `compute.csv` | 13 | correspondence generation wall time; fitting wall time; transformation peak GPU memory allocated; transformation wall time per volume |
| Appendix A.5 | `method_checks.csv` | 2 | max over the 10 fits of \|\|Delta mu_V\|\|_2, block I; max over the 10 fits of \|\|Delta mu_V\|\|_2, block J |
| Appendix A.7 | `method_checks.csv` | 3 | largest relative Frobenius difference to float32; relative Frobenius difference to float32; smallest relative Frobenius difference to float32 |
| Appendix B.1 | `method_checks.csv` | 1 | largest fraction of a brain removed by the crop |
| Appendix B.6 | `landmark_localization.csv` | 3 | medmean |
| Appendix B.6 | `linear_segmentation.csv` | 4 | foreground Dice |
| Appendix B.6 | `method_checks.csv` | 2 | directed pairs with both subjects in the view; directed pairs with no training case of the model |
| Appendix C.1.1 | `landmark_localization.csv` | 426 | mean landmark error |
| Appendix C.1.1 | `landmark_localization_paired.csv` | 6 | paired difference of mean landmark errors; paired difference of medmeans |
| Appendix C.1.2 | `landmark_localization_paired.csv` | 4 | paired difference of medmeans |
| Appendix C.1.3 | `linear_segmentation.csv` | 5 | foreground Dice |
| Appendix C.1.3 | `linear_segmentation_paired.csv` | 13 | paired difference of D_cross; paired difference of D_same; paired difference of foreground Dice |
| Appendix C.2.1 | `landmark_localization.csv` | 9 | medmean |
| Appendix C.2.1 | `landmark_localization_paired.csv` | 5 | paired difference of medmeans |
| Appendix C.2.2 | `landmark_localization.csv` | 1 | mean landmark error |
| Appendix C.2.2 | `landmark_localization_paired.csv` | 2 | paired difference of mean landmark errors |
| Appendix C.2.3 | `landmark_localization_paired.csv` | 2 | paired difference of medmeans |
| Appendix C.2.4 | `linear_segmentation.csv` | 4 | D_cross |
| Appendix C.2.4 | `linear_segmentation_paired.csv` | 140 | paired difference of D_cross; paired difference of D_same; paired difference of foreground Dice |
| Appendix C.3 | `registration.csv` | 691 | failed test pairs; mean foreground Dice; paired difference of foreground Dice; standard deviation of HD95 over test pairs; standard deviation of SDlogJ over test pairs; standard deviation of foreground Dice over test pairs |
| Appendix C.4.1 | `landmark_localization.csv` | 12 | medmean |
| Appendix C.4.2 | `landmark_localization.csv` | 8 | medmean |
| Appendix C.4.3 | `compute.csv` | 2 | peak host memory |
| Appendix C.4.3 | `fitting_set_size.csv` | 8 | medmean, mean over the 4 fitting subsets; medmean, one fitting subset |
| Appendix C.4.3 | `landmark_localization.csv` | 20 | medmean |
| Appendix C.5.1 | `landmark_localization_paired.csv` | 68 | change contrast of mean landmark errors; change contrast of medmeans; paired difference of mean landmark errors; paired difference of medmeans |
| Appendix C.5.2 | `blank_input_control.csv` | 13 | foreground Dice, largest with blank input over every direction and both encoders; foreground Dice, smallest with original input over every direction and both encoders; medmean; medmean, minimum over the tied voxels |
| Appendix C.6 | `compute.csv` | 2 | fitting peak GPU device memory; fitting peak GPU memory reserved |
| Appendix C.7.1 | `method_checks.csv` | 4 | largest factor between a method's localization error and its medmean |
