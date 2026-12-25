# Abdominal landmarks: AbdomenMRCT and AMOS22

These are the abdominal landmarks used in the paper. There are 22 anatomical points per volume, on the 16 labeled AbdomenMRCT volumes and on 20 AMOS22 volumes. The landmark annotations were curated by radiologist Falko Ensle.

The images are not included. AbdomenMRCT is Task 1 of the Learn2Reg challenge (training archive `L2R_Task1_MRCT_Train.zip`). AMOS22 is the AMOS22 benchmark release.

## Files

| file | rows | content |
| --- | --- | --- |
| `abdomenmrct_landmarks.csv` | 352 | 16 volumes (8 MR–CT pairs) x 22 landmarks, 314 visible |
| `amos22_landmarks.csv` | 440 | 20 volumes (10 MR and 10 CT from 20 different subjects) x 22 landmarks, 385 visible |

Columns:

| column | meaning |
| --- | --- |
| `case_id` | the image file name in the public release, without `.nii.gz` (AbdomenMRCT: `img0002_tcia_MR`; AMOS22: `amos_0517`) |
| `modality` | MR or CT |
| `landmark`, `name` | landmark number (1–22) and name, as in the table below |
| `x_mm`, `y_mm`, `z_mm` | the point in world coordinates of that image, in millimeters |
| `i`, `j`, `k` | the same point as a continuous voxel index of that image (0-based; integer values are voxel centers) |
| `visible` | 1 if the point is in the image, 0 if not. Coordinates are empty when 0. |

## Coordinates

- **Image.** For AMOS22, the coordinates refer to the released image file at its original resolution and field of view. For AbdomenMRCT, they refer to the Learn2Reg file (`Train/<case_id>.nii.gz` in the training archive). Learn2Reg made these files from the TCIA originals by a groupwise affine pre-alignment, reorienting, resampling to 2 mm and cropping or padding to 192 x 160 x 192 voxels. The paper used them without further resampling.
- **World coordinates** come from the image's NIfTI header, in millimeters. They are RAS+: x increases towards the patient's right, y towards anterior and z towards superior. `(x, y, z, 1) = affine @ (i, j, k, 1)`, where the affine is the header's sform. In LPS coordinates, as 3D Slicer markup files store them, the point is `(-x, -y, z)`.
- **Voxel index** `(i, j, k)` indexes the image array as stored in the file, axis 0 first.
- All AbdomenMRCT images have the affine diag(2, 2, 2, 1) with origin 0, so `x = 2i`, `y = 2j` and `z = 2k`.

## Visibility

A point is visible (`visible` = 1) when the rater placed it. It is not visible (0) when it lies outside the image, when the image edge cuts the structure in the direction that defines the point, or when the organ is absent. The placement rules below give the details. On AMOS22, the rater left one point unreviewed. It is marked 0 and is not used. A pair of volumes is scored on the landmarks visible in both.

## The 22 landmarks

A core of 16 points in the upper abdomen (1–16) and a lower extension of 6 points (17–22), scored only where they lie inside the image.

| # | landmark | definition and placement |
| --- | --- | --- |
| 1 | T10 body center | The center of the T10 vertebral body: the body only, without pedicles, posterior elements or discs. S-I: midway between its superior and inferior endplates. In that axial plane: midway between the anterior and posterior cortex, and between the left and right cortex. |
| 2 | T11 body center | As 1, for T11. |
| 3 | T12 body center | As 1, for T12, the vertebra that carries the 12th (last) rib. |
| 4 | L1 body center | As 1, for L1. |
| 5 | L2 body center | As 1, for L2. |
| 6 | L3 body center | As 1, for L3. |
| 7 | Splenoportal confluence | The point where the splenic vein and the superior mesenteric vein join to form the portal vein, behind the pancreatic neck, at the center of the vessel lumen at the junction. |
| 8 | Right adrenal centroid | The center of the right adrenal gland. S-I: the middle of the gland's superior–inferior extent. In that axial slice: the center of the gland's cross-section; for a V- or Y-shaped section, the junction of the limbs. |
| 9 | Left adrenal centroid | As 8, for the left adrenal gland. |
| 10 | Gallbladder fundus | The tip of the fundus: the point of the gallbladder furthest in the anterior–inferior direction, on the inner surface of its wall (the edge of the lumen). |
| 11 | Pancreatic tail, tip | The most lateral point of the pancreatic tail: the end towards the splenic hilum, at the edge of the parenchyma. |
| 12 | Right kidney, upper pole | The most superior point of the right kidney's parenchyma: the center of its cross-section in the most superior axial slice that shows kidney. The adrenal is not part of it. |
| 13 | Left kidney, upper pole | As 12, for the left kidney. |
| 14 | Liver dome | The most superior point of the liver, under the right hemidiaphragm: the center of the liver's cross-section in the most superior axial slice that shows liver. |
| 15 | Spleen, upper pole | The most superior point of the spleen: the center of its cross-section in the most superior axial slice that shows spleen. |
| 16 | Spleen, inferior tip | The most inferior point of the spleen: as 15, in the most inferior slice. |
| 17 | L4 body center | As 1, for L4 (lower extension). |
| 18 | L5 body center | As 1, for L5, the last lumbar vertebra above the sacrum. |
| 19 | Aortic bifurcation | Where the abdominal aorta divides into the two common iliac arteries: the center of the lumen at the level of the crotch of the bifurcation. |
| 20 | Inferior vena cava confluence | Where the two common iliac veins join to form the inferior vena cava: the center of the lumen at the junction. |
| 21 | Right kidney, lower pole | The most inferior point of the right kidney's parenchyma: as 12, in the most inferior slice. |
| 22 | Left kidney, lower pole | As 21, for the left kidney. |

**Placement rules.**
- Extreme points (poles, dome, tips): the last slice where the structure is visible along the stated direction; the point is the center of the structure's cross-section in that slice. "Superior" and "inferior" are along the body's long axis, the axial slice direction. On thick-slice AMOS22 CT (about 5 mm), the point is placed in that last slice, without interpolation between slices.
- Truncation: a point outside the image, or on a structure cut by the image edge in the direction that defines the point, is not visible. An extreme point counts as cut when the structure reaches within about 4 mm of the edge; a vertebral body when its superior or inferior endplate is not inside the image; a junction when its branches are not visible for at least 4 mm beyond it.
- An absent organ (for example after nephrectomy or cholecystectomy) is not visible.
- Vertebral levels are counted from the sacrum where it is in the image (L5 is the last lumbar vertebra above S1), otherwise from the 12th rib (T12 is the lowest vertebra carrying a rib). If neither is in the image, the vertebral points are not visible.

## Procedure

In the words of the paper (Appendix B):

AbdomenMRCT: "The landmarks of the labeled pairs and of the AMOS22 manual set were placed by the same single rater, a radiologist and co-author of this study, so there is no inter-rater estimate. On each of the 16 labeled AbdomenMRCT volumes, up to 22 landmarks, the same set in MR and CT, were set by that rater, who reviewed and corrected proposals of an automatic segmentation tool (TotalSegmentator) for six of the eight pairs and placed the landmarks of the other two pairs from scratch. A proposal served only as a starting point, which the rater confirmed or moved, and points outside a volume's field of view are omitted."

AMOS22: "For the manual landmarks, ten MR and ten CT cases were drawn at random with a fixed seed from the segmentation test cases, without looking at the images. They belong to twenty different subjects, so no MR and CT case of the same subject is paired. Each of the 100 MR–CT subject pairs is evaluated in both directions, which gives 200 directed pairs. The rater checked proposals from an automatic segmentation tool on all twenty full-field volumes and confirmed, moved, placed or marked as not visible 439 of the 440 points (the remaining point was left unreviewed and is not used). The rater's final point, mapped into the crop, is the reference, a point outside the crop is not scored, and a directed pair is scored on the points visible in both volumes. One of the 22 points is not visible in any of the ten MR volumes, so 21 points are scored, and inferior points are less often visible in MR."

In the paper, the AMOS22 images were reoriented, resampled to 2 mm and cropped to 192 x 160 x 192 voxels about the center of their organ labels (Appendix B). Every visible AMOS22 point lies inside that crop.

## Credit

The landmark annotations were curated by radiologist Falko Ensle. Please cite the paper when you use them.
