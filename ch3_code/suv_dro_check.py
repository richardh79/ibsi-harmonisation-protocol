"""Check SUV conversion against the IBSI-SUV digital reference objects (CC BY 4.0, oncoray/suv_computation).

Two routes are compared with the published expected SUVmin, SUVmedian and SUVmax:
  - independent: suv_independent.py (body-weight SUV, BQML and START pathway only; refuses anything else)
  - mirp: MIRP's own PET conversion, reported through the IBSI statistical features
Error objects (DRO_error_*) are expected to be refused. Tolerance is the precision of the published values
(two decimals); this is a reporting precision, not an IBSI tolerance.

Usage: python suv_dro_check.py <dro_root> <out_csv>
"""
import csv
import subprocess
import sys
from pathlib import Path

import pandas as pd

root, out_csv = Path(sys.argv[1]), sys.argv[2]
here = Path(__file__).parent
lst = pd.read_csv(root / 'DRO_list.csv', dtype=str)


def mirp_route(pt, mask):
    try:
        from mirp import extract_features
        d = extract_features(write_features=False, export_features=True, image=str(pt), mask=str(mask),
                             image_modality='pet', base_feature_families='statistics',
                             base_discretisation_method='none')[0]
        return f"{float(d['stat_min'].iloc[0]):.4f},{float(d['stat_median'].iloc[0]):.4f},{float(d['stat_max'].iloc[0]):.4f}"
    except Exception as e:
        return f"REFUSED: {type(e).__name__}: {str(e)[:80]}"


def close(got, exp):
    try:
        g = [float(x) for x in got.split(',')]
        e = [float(x) for x in exp]
        return all(abs(round(a, 2) - b) <= 0.005 + 1e-9 for a, b in zip(g, e))
    except ValueError:
        return False


rows = []
for _, r in lst.iterrows():
    folder = root / 'data' / r['ID']
    pt, mask = folder / 'PT', folder / 'mask' / 'DRO_mask.nii.gz'
    if not pt.exists():
        pt = next((p for p in folder.iterdir() if p.is_dir() and p.name not in ('mask', 'RS')), pt)
    is_error = r['ID'].startswith('DRO_error')
    exp = [r['SUVmin_expected'], r['SUVmed_expected'], r['SUVmax_expected']]
    ind = subprocess.run([sys.executable, str(here / 'suv_independent.py'), str(pt), str(mask)],
                         capture_output=True, text=True).stdout.strip() or 'REFUSED: no output'
    mrp = mirp_route(pt, mask)
    def verdict(got):
        if is_error:
            return 'pass (refused)' if got.startswith('REFUSED') else 'FAIL (computed a value)'
        if got.startswith('REFUSED'):
            return 'refused (outside pathway)'
        return 'pass' if close(got, exp) else 'FAIL'
    rows.append((r['Section'], r['ID'], '/'.join(str(x) for x in exp), ind, verdict(ind), mrp, verdict(mrp)))

cols = ['section', 'id', 'expected_min_med_max', 'independent', 'independent_verdict', 'mirp', 'mirp_verdict']
out = pd.DataFrame(rows, columns=cols)
out.to_csv(out_csv, index=False, quoting=csv.QUOTE_MINIMAL)
print(out[['id', 'independent_verdict', 'mirp_verdict']].to_string(index=False))
print()
print('independent:', out['independent_verdict'].value_counts().to_dict())
print('mirp       :', out['mirp_verdict'].value_counts().to_dict())
