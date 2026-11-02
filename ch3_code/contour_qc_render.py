"""Render PET with the propagated GTV contour for visual quality control (review only, never shipped).

Three orthogonal SUV slices through the ROI centroid, contour outlined, one PNG per patient.
Usage: python contour_qc_render.py <sts_root> <roi> <out_dir> <patient> [<patient> ...]
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from suv_independent import series_volume, suv_factor  # noqa: E402
from contours import rasterise  # noqa: E402

root, roi, out = Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3])
for pid in sys.argv[4:]:
    p = root / pid
    files, vol, aff = series_volume(next(p.glob('PT_*')))
    suv = vol * suv_factor(files)
    m = rasterise(next(next(p.glob('RTSTRUCT_*')).glob('*.dcm')), roi, suv.shape, aff)
    k, i, j = (int(round(c)) for c in np.argwhere(m).mean(0))
    vmax = np.percentile(suv[m], 99) * 1.2
    fig, ax = plt.subplots(1, 3, figsize=(12, 4.2))
    for a, (img, msk, t) in zip(ax, [(suv[k], m[k], 'axial'), (suv[:, i, :], m[:, i, :], 'coronal'), (suv[:, :, j], m[:, :, j], 'sagittal')]):
        a.imshow(img, cmap='gray_r', vmin=0, vmax=vmax, aspect='auto' if t != 'axial' else 'equal')
        if msk.any():
            a.contour(msk, levels=[0.5], colors='red', linewidths=1)
        a.set_title(t); a.axis('off')
    fig.suptitle(f'{pid} {roi}: SUVmax in ROI {suv[m].max():.1f}, volume {m.sum() * abs(np.linalg.det(aff[:3, :3])) / 1000:.0f} ml')
    fig.savefig(out / f'{pid}_{roi}.png', dpi=80, bbox_inches='tight'); plt.close(fig)
    print('rendered', pid)
