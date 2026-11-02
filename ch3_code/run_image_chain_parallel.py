"""Run the image perturbation chain of extract_perturbed.py in parallel subsets, then merge.

Each subset writes to its own folder; the merge checks that every eligible patient appears exactly once and
writes perturbed_image_fbs<w>.csv with the same JSON record as a serial run.
Usage: python run_image_chain_parallel.py <cohort_table.csv> <sts_root> <out_dir> <bin_width> <n_jobs>
"""
import json
import subprocess
import sys
from pathlib import Path

import pandas as pd

table, root, out, width, n = sys.argv[1], sys.argv[2], Path(sys.argv[3]), sys.argv[4], int(sys.argv[5])
pts = pd.read_csv(table).query('eligible')['patient'].tolist()
parts = [pts[i::n] for i in range(n)]
here = Path(__file__).parent
procs = []
for i, sub in enumerate(parts):
    d = out / f'_image_part{i}'
    d.mkdir(parents=True, exist_ok=True)
    log = open(d / 'log.txt', 'w')
    procs.append(subprocess.Popen([sys.executable, str(here / 'extract_perturbed.py'), table, root, str(d), 'image',
                                   width, *sub], stdout=log, stderr=subprocess.STDOUT))
codes = [p.wait() for p in procs]
print('exit codes', codes)
if any(codes):
    sys.exit('a subset failed; see _image_part*/log.txt')
stem = f'perturbed_image_fbs{float(width):g}'
frames = [pd.read_csv(out / f'_image_part{i}' / f'{stem}_subset.csv') for i in range(n)]
d = pd.concat(frames, ignore_index=True)
counts = d.groupby('patient').size()
assert sorted(counts.index) == sorted(pts), 'patients missing or extra'
assert counts.nunique() == 1, f'unequal perturbations: {counts.value_counts().to_dict()}'
d.to_csv(out / f'{stem}.csv', index=False)
meta = json.loads((out / '_image_part0' / f'{stem}_subset.json').read_text())
meta.update(n_patients=int(counts.size), rows=int(len(d)), parallel_subsets=n)
(out / f'{stem}.json').write_text(json.dumps(meta, indent=1))
print(f'merged {counts.size} patients x {counts.iloc[0]} perturbations -> {stem}.csv')
