"""Checks on the worked-case cohort: SUV conversion and contour handling, two independent routes.

For every patient with a PET-grid RTSTRUCT:
  independent route  suv_independent.py conversion (body-weight SUV, refuses outside the BQML/START pathway)
                     plus an even-odd polygon fill of the named ROI in voxel-index space
  MIRP route         MIRP 2.7.0 reading the DICOM series and RTSTRUCT itself
Reported: SUVmax, SUVmean and voxel volume from both routes, and a tumour-to-shell uptake ratio from the
independent route (mean SUV inside the ROI over mean SUV in a shell around it), a sanity check that the
propagated contour sits on the lesion. The shell width is a screening choice recorded in the output.

Usage: python cohort_suv_contour_check.py <sts_root> <roi_name> <out_csv> [shell_mm]
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pydicom
from matplotlib.path import Path as MplPath
from scipy import ndimage as ndi

sys.path.insert(0, str(Path(__file__).parent))
from suv_independent import Refused, series_volume, suv_factor  # noqa: E402
from contours import rasterise  # noqa: E402

root, roi, out_csv = Path(sys.argv[1]), sys.argv[2], sys.argv[3]
shell_mm = float(sys.argv[4]) if len(sys.argv) > 4 else 10.0


def mirp_route(pt_dir, rt_dir, roi_name):
    from mirp import extract_features
    d = extract_features(write_features=False, export_features=True, image=str(pt_dir), mask=str(rt_dir),
                         roi_name=roi_name, image_modality='pet',
                         base_feature_families=['statistics', 'morphology'], base_discretisation_method='none')[0]
    return float(d['stat_max'].iloc[0]), float(d['stat_mean'].iloc[0]), float(d['morph_volume'].iloc[0])


rows = []
for pdir in sorted(p for p in root.iterdir() if p.is_dir()):
    pt = next(pdir.glob('PT_*'), None)
    rt = next(pdir.glob('RTSTRUCT_*'), None)
    row = dict(patient=pdir.name, roi=roi)
    if pt is None or rt is None:
        row['status'] = 'missing PET or RTSTRUCT'
        rows.append(row)
        continue
    try:
        files, vol, affine = series_volume(pt)
        suv = vol * suv_factor(files)
        mask = rasterise(next(rt.glob('*.dcm')), roi, suv.shape, affine)
        if mask is None or not mask.any():
            row['status'] = f'{roi} absent'
            rows.append(row)
            continue
        vox_ml = abs(np.linalg.det(affine[:3, :3])) / 1000.0
        spacing = np.linalg.norm(affine[:3, :3], axis=0)
        grow = ndi.distance_transform_edt(~mask, sampling=spacing) <= shell_mm
        shell = grow & ~mask
        row.update(ind_suvmax=float(suv[mask].max()), ind_suvmean=float(suv[mask].mean()),
                   ind_volume_ml=float(mask.sum() * vox_ml),
                   tumour_to_shell=float(suv[mask].mean() / suv[shell].mean()) if shell.any() else np.nan,
                   pixel_mm=float(spacing[1]), status='ok')
    except Refused as e:
        row['status'] = f'independent refused: {e}'
    try:
        mx, mn, v = mirp_route(pt, rt, roi)
        row.update(mirp_suvmax=mx, mirp_suvmean=mn, mirp_volume_ml=v / 1000.0)
    except Exception as e:
        row['mirp_status'] = f'{type(e).__name__}: {str(e)[:80]}'
    rows.append(row)
    print(row.get('patient'), row.get('status'), round(row.get('ind_suvmax', np.nan), 3), round(row.get('mirp_suvmax', np.nan), 3), flush=True)

out = pd.DataFrame(rows)
out['shell_mm'] = shell_mm
if {'ind_suvmax', 'mirp_suvmax'} <= set(out.columns):
    out['suvmax_rel_diff'] = (out['mirp_suvmax'] - out['ind_suvmax']) / out['ind_suvmax']
    out['suvmean_rel_diff'] = (out['mirp_suvmean'] - out['ind_suvmean']) / out['ind_suvmean']
    out['volume_rel_diff'] = (out['mirp_volume_ml'] - out['ind_volume_ml']) / out['ind_volume_ml']
out.to_csv(out_csv, index=False)
print()
print(out['status'].value_counts().to_string())
cols = [c for c in ('suvmax_rel_diff', 'suvmean_rel_diff', 'volume_rel_diff', 'tumour_to_shell') if c in out]
print(out[cols].describe().round(4).to_string())
