"""
Geometry helpers for saving volumes from every stage (original, missing,
reconstructed, refined) at one shared shape with a physically correct affine.

Volumes are resized anisotropically for processing, for example (240, 240, 155) to
(32, 128, 128). The affine is scaled from the original volume so the physical extent
is preserved and viewers such as ITK-SNAP or FSLeyes display correct proportions.
assert_same_geometry() checks that all stage volumes match before plotting.
"""

import numpy as np
import nibabel as nib


def resized_affine(orig_affine, orig_shape, target_shape):
    """
    Affine for a volume that was resized from orig_shape to target_shape with
    scipy.ndimage.zoom using the SAME axis order (target axis i maps to original axis i,
    which is exactly how the dataset loaders resize the NIfTI target).

    Scaling each axis by orig_dim / target_dim preserves the physical field of view,
    so the resized volume displays at correct proportions instead of shrinking.
    """
    orig_affine = np.asarray(orig_affine, dtype=np.float64)
    scale = np.ones(4, dtype=np.float64)
    for i in range(3):
        scale[i] = float(orig_shape[i]) / float(target_shape[i])
    return orig_affine @ np.diag(scale)


def anisotropic_affine(orig_shape, target_shape):
    """
    Fallback affine when no source NIfTI affine is available. Builds a diagonal affine
    whose per-axis voxel size is orig_dim / target_dim, so the physical extent matches a
    volume of size orig_shape at unit spacing. Same anti-shrink effect as resized_affine.
    """
    spacing = [float(orig_shape[i]) / float(target_shape[i]) for i in range(3)]
    affine = np.eye(4, dtype=np.float64)
    for i in range(3):
        affine[i, i] = spacing[i]
    return affine


def save_volume(array, path, affine):
    """Save a 3D array as a NIfTI with the given affine, as float32, contiguous."""
    array = np.ascontiguousarray(np.asarray(array, dtype=np.float32))
    if array.ndim != 3:
        raise ValueError(f"Expected a 3D volume, got shape {array.shape}")
    nib.save(nib.Nifti1Image(array, np.asarray(affine, dtype=np.float64)), path)


def assert_same_geometry(volumes, affines=None, atol=1e-6):
    """
    Verify every volume shares the same shape (and affine, if given). Raises with a clear
    message if not. Call this on the four stage arrays before plotting so a mismatch is
    caught immediately rather than showing up as a disfigured panel.
    """
    shapes = [tuple(v.shape) for v in volumes]
    if len(set(shapes)) != 1:
        raise AssertionError(f"Stage volumes have mismatched shapes: {shapes}")
    if affines is not None:
        ref = np.asarray(affines[0], dtype=np.float64)
        for k, a in enumerate(affines[1:], start=1):
            if not np.allclose(ref, np.asarray(a, dtype=np.float64), atol=atol):
                raise AssertionError(f"Stage volume {k} has a different affine than stage 0")
    return True
