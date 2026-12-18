"""Contact sheet of every patient: coronal SUV slice through the ROI centroid with the contour (visual quality control).

Usage: python contour_qc_sheet.py <sts_root> <roi> <out_png>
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

root, roi, out = Path(sys.argv[1]), sys.argv[2], sys.argv[3]
pts = [p for p in sorted(root.iterdir()) if p.is_dir() and any(p.glob('RTSTRUCT_*'))]
fig, axes = plt.subplots(5, 10, figsize=(20, 14))
for ax, p in zip(axes.ravel(), pts):
    files, vol, aff = series_volume(next(p.glob('PT_*')))
    suv = vol * suv_factor(files)
    m = rasterise(next(next(p.glob('RTSTRUCT_*')).glob('*.dcm')), roi, suv.shape, aff)
    k, i, j = (int(round(c)) for c in np.argwhere(m).mean(0))
    lo, hi = max(k - 40, 0), min(k + 40, suv.shape[0])
    img, msk = suv[lo:hi, i, :], m[lo:hi, i, :]
    ax.imshow(img, cmap='gray_r', vmin=0, vmax=np.percentile(suv[m], 99) * 1.2, aspect='auto')
    if msk.any():
        ax.contour(msk, levels=[0.5], colors='red', linewidths=0.8)
    ax.set_title(p.name, fontsize=9); ax.axis('off')
for ax in axes.ravel()[len(pts):]:
    ax.axis('off')
fig.savefig(out, dpi=55, bbox_inches='tight')
print(len(pts), 'patients on', out)
