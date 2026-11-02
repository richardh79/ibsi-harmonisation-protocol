"""Conversion-only check: compare SUV voxel by voxel between MIRP and the independent route.

Both routes read the same DICOM series. MIRP exports its converted image as an array; the independent route
converts with suv_independent.py. The arrays are aligned by matching shapes (MIRP stores z, y, x) and the
voxel-wise ratio is summarised, so mask rasterisation plays no part. The mask is passed to MIRP only because
its importer requires one; no ROI statistic is used.

Usage: python suv_voxelwise_check.py <sts_root> <out_csv>
"""
import contextlib
import io
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from mirp import extract_images

sys.path.insert(0, str(Path(__file__).parent))
from suv_independent import Refused, series_volume, suv_factor  # noqa: E402

root, out_csv = Path(sys.argv[1]), sys.argv[2]
rows = []
for p in sorted(x for x in root.iterdir() if x.is_dir()):
    pt, rt = next(p.glob('PT_*')), next(p.glob('RTSTRUCT_*'), None)
    if rt is None:
        rows.append(dict(patient=p.name, status='no RTSTRUCT for the importer'))
        continue
    try:
        files, vol, aff = series_volume(pt)
        ind = vol * suv_factor(files)
    except Refused as e:
        rows.append(dict(patient=p.name, status=f'independent refused: {e}'))
        continue
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        res = extract_images(export_images=True, image_export_format='numpy', image=str(pt), mask=str(rt),
                             roi_name='GTV_Mass', image_modality='pet')
    img = res[0][0] if isinstance(res[0], (list, tuple)) else res[0]
    mirp = np.asarray(img[0] if isinstance(img, (list, tuple)) else img, float)
    if mirp.shape != ind.shape:
        rows.append(dict(patient=p.name, status=f'shape mismatch {mirp.shape} vs {ind.shape}'))
        continue
    pos = ind > 0.05 * ind.max()
    candidates = {'as stored': mirp, 'rows flipped': mirp[:, ::-1, :], 'slices flipped': mirp[::-1]}
    best = min(candidates, key=lambda k: np.nanmedian(np.abs(candidates[k][pos] / ind[pos] - 1)))
    r = candidates[best][pos] / ind[pos]
    rows.append(dict(patient=p.name, status='ok', alignment=best, n_voxels=int(pos.sum()),
                     ratio_median=float(np.median(r)), ratio_p01=float(np.percentile(r, 1)),
                     ratio_p99=float(np.percentile(r, 99)), max_abs_rel=float(np.max(np.abs(r - 1)))))
    print(rows[-1]['patient'], best, round(rows[-1]['ratio_median'], 6), round(rows[-1]['max_abs_rel'], 6), flush=True)

out = pd.DataFrame(rows)
out.to_csv(out_csv, index=False)
ok = out[out.status == 'ok']
print()
print(out.status.value_counts().to_string())
print(ok[['ratio_median', 'max_abs_rel']].describe().to_string())
