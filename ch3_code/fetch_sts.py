"""Download PET series and PET-grid RTSTRUCTs for TCIA Soft-tissue-Sarcoma (CC BY 3.0) via the NBIA v1 API.

Writes one folder per series under <out>/<PatientID>/<Modality>_<SeriesDescription>/ and a manifest CSV.
Usage: python fetch_sts.py <series_json> <out_dir>
"""
import csv, io, json, sys, time, urllib.request, zipfile, hashlib
from pathlib import Path

series_json, out = sys.argv[1], Path(sys.argv[2])
B = 'https://services.cancerimagingarchive.net/nbia-api/services/v1/getImage?SeriesInstanceUID='
d = json.load(open(series_json))
want = [s for s in d if s['Modality'] == 'PT' or (s['Modality'] == 'RTSTRUCT' and s.get('SeriesDescription') == 'RTstruct_PET')]
rows = []
for s in sorted(want, key=lambda s: (s['PatientID'], s['Modality'])):
    dst = out / s['PatientID'] / f"{s['Modality']}_{s.get('SeriesDescription', '').replace(' ', '_')}"
    if dst.exists() and any(dst.iterdir()):
        rows.append((s['PatientID'], s['Modality'], s.get('SeriesDescription'), s['SeriesInstanceUID'], 'cached', ''))
        continue
    for attempt in range(3):
        try:
            raw = urllib.request.urlopen(urllib.request.Request(B + s['SeriesInstanceUID'], headers={'User-Agent': 'Mozilla/5.0'}), timeout=600).read()
            dst.mkdir(parents=True, exist_ok=True)
            with zipfile.ZipFile(io.BytesIO(raw)) as z:
                for n in z.namelist():
                    name = Path(n).name
                    if name and not name.startswith('.') and '..' not in n:
                        (dst / name).write_bytes(z.read(n))
            rows.append((s['PatientID'], s['Modality'], s.get('SeriesDescription'), s['SeriesInstanceUID'], 'ok', hashlib.sha256(raw).hexdigest()[:16]))
            break
        except Exception as e:
            err = repr(e)[:100]; time.sleep(5)
    else:
        rows.append((s['PatientID'], s['Modality'], s.get('SeriesDescription'), s['SeriesInstanceUID'], 'FAILED', err))
    time.sleep(0.3)
with open(out / 'manifest.csv', 'w', newline='') as fh:
    w = csv.writer(fh); w.writerow(['patient', 'modality', 'description', 'series_uid', 'status', 'zip_sha256_16']); w.writerows(rows)
print(sum(r[4] in ('ok', 'cached') for r in rows), 'of', len(rows), 'series downloaded')
