"""Build the reproducible patient-level table for the worked case.

Joins, per patient: PET acquisition attributes read from the full downloaded series (every slice, not one
header), the scan-start rule and uptake time from suv_independent.py, contour availability, the SUV and
contour cross-check, and the clinical spreadsheet. Records the clinical file's checksum. Re-running this
script regenerates every cohort count the chapter quotes.

Usage: python build_cohort_table.py <data_root> <out_dir>
  <data_root> holds sts/ (downloaded series), series.json and INFOclinical_STS.xlsx
"""
import hashlib
import json
import sys
from pathlib import Path

import pandas as pd
import pydicom

sys.path.insert(0, str(Path(__file__).parent))
from suv_independent import Refused, series_volume, suv_factor  # noqa: E402

data, out = Path(sys.argv[1]), Path(sys.argv[2])
out.mkdir(parents=True, exist_ok=True)
clin_path = data / 'INFOclinical_STS.xlsx'
checksum = hashlib.sha256(clin_path.read_bytes()).hexdigest()

rows = []
for p in sorted(x for x in (data / 'sts').iterdir() if x.is_dir()):
    pt = next(p.glob('PT_*'))
    heads = [pydicom.dcmread(f, stop_before_pixels=True) for f in sorted(pt.glob('*.dcm'))]
    spacing = {tuple(round(float(v), 5) for v in h.PixelSpacing) for h in heads}
    thick = {round(float(h.SliceThickness), 3) for h in heads}
    recon = {str(h.get('ReconstructionMethod', '')) for h in heads}
    soft = {str(h.get('SoftwareVersions', '')) for h in heads}
    row = dict(patient=p.name, n_slices=len(heads),
               pixel_mm=';'.join(f'{s[0]:g}' for s in sorted(spacing)), slice_mm=';'.join(map(str, sorted(thick))),
               recon=';'.join(sorted(recon)), software=';'.join(sorted(soft)),
               series_description=str(heads[0].get('SeriesDescription', '')),
               consistent_geometry=len(spacing) == 1 and len(thick) == 1)
    try:
        files, _, _ = series_volume(pt)
        _, rule, elapsed = suv_factor(files, report=True)
        row.update(scan_start_rule=rule, uptake_min=round(elapsed / 60, 1))
    except Refused as e:
        row.update(scan_start_rule=f'refused: {e}')
    rt = next(p.glob('RTSTRUCT_*'), None)
    names = []
    if rt is not None:
        d = pydicom.dcmread(next(rt.glob('*.dcm')), stop_before_pixels=True)
        names = [r.ROIName.strip() for r in d.StructureSetROISequence]
    row.update(has_gtv_mass='GTV_Mass' in names, has_gtv_edema='GTV_Edema' in names)
    rows.append(row)

cohort = pd.DataFrame(rows)
xs = pd.read_excel(clin_path, sheet_name=None)
info = xs['Clinical Information'].rename(columns={'Patient ID': 'patient'})
info = info[info['patient'].astype(str).str.startswith('STS_')]
outcome = xs['Outcome vector'].rename(columns={'Patient ID': 'patient'})
keep = ['patient', 'Age', 'Sex', 'Grade', 'Histological type', 'Site of primary STS', 'Treatment']
cohort = cohort.merge(info[keep], on='patient', how='left').merge(outcome, on='patient', how='left')

check = Path(__file__).parent / 'gate' / 'cohort_gtv_mass.csv'
if check.exists():
    c = pd.read_csv(check)[['patient', 'ind_suvmax', 'ind_volume_ml', 'tumour_to_shell', 'suvmax_rel_diff']]
    cohort = cohort.merge(c, on='patient', how='left')

cohort['eligible'] = cohort['has_gtv_mass'] & cohort['consistent_geometry'] & ~cohort['scan_start_rule'].astype(str).str.startswith('refused')
cohort.to_csv(out / 'cohort_table.csv', index=False)
(out / 'cohort_provenance.json').write_text(json.dumps({
    'clinical_file': clin_path.name, 'clinical_sha256': checksum,
    'series_manifest': 'sts/manifest.csv', 'n_patients_downloaded': int(len(cohort)),
    'n_eligible': int(cohort['eligible'].sum()),
    'excluded': cohort.loc[~cohort['eligible'], 'patient'].tolist(),
}, indent=1))

el = cohort[cohort['eligible']]
print(f'downloaded {len(cohort)}, eligible {len(el)}; excluded {cohort.loc[~cohort.eligible, "patient"].tolist()}')
print('geometry consistent in every series:', bool(cohort['consistent_geometry'].all()))
print(pd.crosstab(el['pixel_mm'], el['LungMets'], margins=True))
print(pd.crosstab(el['pixel_mm'], el['Grade'], margins=True))
print(pd.crosstab(el['pixel_mm'], el['has_gtv_edema'], margins=True))
print(el.groupby('pixel_mm')['uptake_min'].median())
