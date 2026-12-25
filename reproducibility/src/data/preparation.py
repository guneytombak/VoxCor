"""From the source volumes to the evaluation grid.

The steps are bias-field correction, resampling, cropping and intensity scaling. Every step
keeps the header correct, so that world coordinates (landmarks) stay valid. The settings of
each cohort are in ``config/data/preparation.yaml``.
"""
from __future__ import annotations

from typing import Optional, Sequence, Tuple

import nibabel as nib
import numpy as np
from scipy import ndimage


# ── Bias-field correction ───────────────────────────────────────

def bias_field(volume: np.ndarray, mask: np.ndarray, spacing: Sequence[float]) -> np.ndarray:
    """Estimate the N4 bias field of an MR volume. The volume is then divided by it.

    Args:
        volume: (X, Y, Z) MR volume.
        mask: (X, Y, Z) region in which the field is estimated.
        spacing: voxel size in mm, one value per axis.

    Returns:
        (X, Y, Z) float64 bias field.
    """
    import SimpleITK as sitk

    # One thread makes the result independent of the number of processors.
    sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(1)

    volume, mask = np.asarray(volume, np.float64), np.asarray(mask, bool)
    positive = np.maximum(volume, 0) + 1e-3 * np.percentile(volume[mask], 99)

    # SimpleITK reads the array axes in reverse order.
    image = sitk.GetImageFromArray(np.where(mask, positive, 0).astype(np.float32))
    image.SetSpacing([float(s) for s in spacing[::-1]])
    inside = sitk.GetImageFromArray(mask.astype(np.uint8))
    inside.CopyInformation(image)

    # Four levels of 50 iterations and four control points, at shrink factor 4.
    n4 = sitk.N4BiasFieldCorrectionImageFilter()
    n4.SetMaximumNumberOfIterations([50] * 4)
    n4.SetConvergenceThreshold(1e-6)
    n4.SetNumberOfControlPoints([4] * 3)
    n4.SetNumberOfThreads(1)
    n4.SetNumberOfWorkUnits(1)
    n4.Execute(sitk.Shrink(image, [4] * 3), sitk.Shrink(inside, [4] * 3))

    return np.exp(
        sitk.GetArrayFromImage(n4.GetLogBiasFieldAsImage(image)).astype(np.float64)
    )


def body_mask(volume: np.ndarray) -> np.ndarray:
    """Find the body in an abdominal MR volume.

    The body is the largest component above a tenth of the 99th percentile, with its holes
    filled.

    Args:
        volume: (X, Y, Z) MR volume.

    Returns:
        (X, Y, Z) boolean mask.
    """
    cube = np.ones((3, 3, 3))
    above = ndimage.binary_closing(
        volume > 0.1 * np.percentile(volume, 99),
        structure=cube,
        iterations=2,
    )
    component, _ = ndimage.label(above, structure=cube)
    return ndimage.binary_fill_holes(
        component == 1 + np.argmax(np.bincount(component.ravel())[1:])
    )


# ── Resampling and cropping ─────────────────────────────────────

def resample(
    image: nib.Nifti1Image,
    axcodes: str,
    shape: Optional[Sequence[int]] = None,
    spacing: Optional[float] = None,
    nearest: bool = False,
) -> nib.Nifti1Image:
    """Reorient an image and resample it to a shape or to a voxel size.

    The grid is kept when neither ``shape`` nor ``spacing`` is given.

    Args:
        image: the source image.
        axcodes: directions in which the array axes of the result increase, for example "RAS".
        shape: number of voxels per axis of the result.
        spacing: voxel size of the result in mm.
        nearest: nearest-neighbor interpolation for label maps, instead of linear.

    Returns:
        The resampled image, uint8 with ``nearest`` and float32 otherwise.
    """
    image = image.as_reoriented(
        nib.orientations.ornt_transform(
            nib.io_orientation(image.affine),
            nib.orientations.axcodes2ornt(axcodes),
        )
    )

    zoom = [1.0] * 3
    if shape is not None:
        zoom = [m / n for m, n in zip(shape, image.shape)]
    elif spacing is not None:
        zoom = [s / spacing for s in image.header.get_zooms()[:3]]

    array = np.asarray(image.dataobj).astype(np.float32)
    if zoom != [1.0] * 3:
        array = ndimage.zoom(array, zoom, order=0 if nearest else 1)

    # ndimage.zoom maps the first and the last voxel centers onto each other, so that one step
    # is (n - 1) / (m - 1) old voxels.
    step = (np.array(image.shape[:3]) - 1) / (np.array(array.shape) - 1)
    return nib.Nifti1Image(
        np.rint(array).astype(np.uint8) if nearest else array,
        image.affine @ np.diag([*step, 1.0]),
    )


def crop(
    image: nib.Nifti1Image,
    start: Sequence[int],
    shape: Sequence[int],
    fill: float = 0,
) -> nib.Nifti1Image:
    """Cut a window out of an image and pad it where it leaves the volume.

    Args:
        image: the source image.
        start: first voxel of the window. It may be negative.
        shape: number of voxels per axis of the window.
        fill: value outside the volume.

    Returns:
        The window as an image of ``shape`` voxels.
    """
    array, start = np.asarray(image.dataobj), np.asarray(start)
    out = np.full(shape, fill, dtype=array.dtype)

    # The part of the window that lies inside the volume.
    lo, hi = np.maximum(start, 0), np.minimum(start + shape, array.shape)
    out[tuple(map(slice, lo - start, hi - start))] = array[tuple(map(slice, lo, hi))]

    shift = np.eye(4)
    shift[:3, 3] = start
    return nib.Nifti1Image(out, image.affine @ shift)


def organ_window(organs: nib.Nifti1Image, shape: Sequence[int]) -> Tuple[int, ...]:
    """Center a window on the organs (AMOS22).

    The center is the mean coordinate of all voxels with an organ label.

    Args:
        organs: the organ label map.
        shape: number of voxels per axis of the window.

    Returns:
        The first voxel of the window.
    """
    center = [axis.mean() for axis in np.nonzero(np.asarray(organs.dataobj))]
    return tuple(int(round(c)) - n // 2 for c, n in zip(center, shape))


# ── Intensity scaling ───────────────────────────────────────────

def scale(
    volume: np.ndarray,
    percentiles_of: str,
    mask: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Clip a brain volume at its 1st and 99th percentiles and scale it to [0, 1].

    Args:
        volume: (X, Y, Z) brain volume.
        percentiles_of: the voxels that give the percentiles:

            - "slices": the 256 central coronal slices, background included (HCP, AFIDs-HCP).
            - "mask": the brain mask (Cam-CAN).
            - "positive": the voxels above zero (BraTS 2023, BraTS-Reg).

            With "mask" and "positive", all other voxels are set to zero.
        mask: (X, Y, Z) brain mask, needed for "mask".

    Returns:
        (X, Y, Z) float32 volume in [0, 1].
    """
    volume = volume.astype(np.float64)

    if percentiles_of == "slices":
        first = (volume.shape[0] - 256) // 2
        lo, hi = np.percentile(volume[first:first + 256], [1, 99])
        return np.clip((volume - lo) / (hi - lo), 0, 1).astype(np.float32)

    inside = volume > 0 if percentiles_of == "positive" else np.asarray(mask, bool)
    lo, hi = np.percentile(volume[inside], [1, 99])
    return np.where(inside, np.clip((volume - lo) / (hi - lo), 0, 1), 0).astype(np.float32)
