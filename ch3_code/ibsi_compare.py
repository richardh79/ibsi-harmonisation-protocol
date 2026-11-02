"""Compare computed features with IBSI reference values, translating IBSI reference tags to MIRP names.

Usage: python ibsi_compare.py <computed_csv> <reference_csv> <out_csv>
The computed CSV has feature names as its index and one value column.
"""
import re
import sys
from math import floor, log10

import pandas as pd

AGG = {'2D_avg': '2d_avg', '2D_comb': '2d_s_mrg', '2_5D_avg': '2.5d_d_mrg', '2_5D_comb': '2.5d_v_mrg',
       '3D_avg': '3d_avg', '3D_comb': '3d_v_mrg'}
DIM = {'2D': '2d', '2_5D': '2.5d', '3D': '3d'}


def to_mirp(tag):
    m = re.match(r'^(cm|rlm)_(.+)_(2D_avg|2D_comb|2_5D_avg|2_5D_comb|3D_avg|3D_comb)$', tag)
    if m:
        fam, name, agg = m.groups()
        return f"{fam}_{name}_d1_{AGG[agg]}" if fam == 'cm' else f"{fam}_{name}_{AGG[agg]}"
    m = re.match(r'^(szm|dzm|ngt|ngl)_(.+)_(2D|2_5D|3D)$', tag)
    if m:
        fam, name, dim = m.groups()
        return f"ngl_{name}_d1_a0.0_{DIM[dim]}" if fam == 'ngl' else f"{fam}_{name}_{DIM[dim]}"
    return tag


def rounded(x):
    return x if x == 0 else round(x, 3 - int(floor(log10(abs(x)))) - 1)


computed_csv, ref_csv, out_csv = sys.argv[1:4]
comp = pd.read_csv(computed_csv, index_col=0).iloc[:, 0]
ref = pd.read_csv(ref_csv, sep=';')
rows = []
for _, r in ref.iterrows():
    name = to_mirp(r['tag'])
    refv, tol = float(r['reference value']), float(r['tolerance'])
    if name not in comp.index:
        cands = [i for i in comp.index if re.match(re.escape(name) + r'_(fbs|fbn)_[wn][0-9.]+$', i)]
        if len(cands) == 1:
            name = cands[0]
    if r['tag'].endswith(('_init_img', '_interp_img', '_init_roi', '_interp_roi', '_reseg_roi')) and name not in comp.index:
        rows.append((r['tag'], name, refv, tol, None, 'diagnostic, not exported'))
        continue
    if name not in comp.index or pd.isna(comp[name]):
        rows.append((r['tag'], name, refv, tol, None, 'not computed'))
        continue
    v = float(comp[name])
    ok = abs(rounded(v) - refv) <= tol + 1e-9
    rows.append((r['tag'], name, refv, tol, v, 'match' if ok else 'mismatch'))
out = pd.DataFrame(rows, columns=['ibsi_tag', 'mirp_name', 'reference', 'tolerance', 'computed', 'class'])
out.to_csv(out_csv, index=False)
print(out['class'].value_counts().to_string())
bad = out[out['class'] != 'match']
if len(bad):
    print(bad.to_string(index=False))
