"""RTSTRUCT rasterisation onto a DICOM PET grid (even-odd fill in voxel-index space)."""
import numpy as np
import pydicom
from matplotlib.path import Path as MplPath


def rasterise(rt_file, roi_name, shape, affine):
    d = pydicom.dcmread(rt_file)
    num = next((r.ROINumber for r in d.StructureSetROISequence if r.ROIName.strip() == roi_name), None)
    if num is None:
        return None
    seq = next(c.ContourSequence for c in d.ROIContourSequence if c.ReferencedROINumber == num)
    inv = np.linalg.inv(affine)
    mask = np.zeros(shape, bool)
    jj, ii = np.meshgrid(np.arange(shape[2]), np.arange(shape[1]))
    pts = np.column_stack([ii.ravel(), jj.ravel()])
    for c in seq:
        v = np.array(c.ContourData, float).reshape(-1, 3)
        idx = (inv @ np.column_stack([v, np.ones(len(v))]).T).T[:, :3]   # (k, i, j)
        k = int(round(float(np.median(idx[:, 0]))))
        if not 0 <= k < shape[0]:
            continue
        inside = MplPath(idx[:, 1:3]).contains_points(pts).reshape(shape[1], shape[2])
        mask[k] ^= inside                                                 # even-odd: inner rings make holes
    return mask
