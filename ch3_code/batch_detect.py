"""Detect acquisition-protocol batch effects in the worked-case features (Methods 3.5, detection step).

For each feature in the verified set (non-empty, non-constant IBSI features), a Kruskal-Wallis test across the
three batches with Benjamini-Hochberg false-discovery control, and the rank-based effect size epsilon-squared
(Tomczak and Tomczak 2014) reported alongside, because a significance count alone depends on sample size.
Run on both grid arms and both bin widths so the effect of common-grid resampling is visible.
Usage: python batch_detect.py <cohort_table.csv> <features_dir> <out_csv> [fdr_q]
"""
import glob
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import fligner, kruskal

table, fdir, out_csv = sys.argv[1], Path(sys.argv[2]), sys.argv[3]
q = float(sys.argv[4]) if len(sys.argv) > 4 else 0.05
c = pd.read_csv(table)
c = c[c['eligible']][['patient', 'pixel_mm']]


def bh(p):
    p = np.asarray(p)
    o = np.argsort(p)
    adj = np.empty_like(p)
    adj[o] = np.minimum.accumulate((p[o] * len(p) / np.arange(1, len(p) + 1))[::-1])[::-1]
    return np.minimum(adj, 1)


rows = []
for f in sorted(glob.glob(str(fdir / 'features_*.csv'))):
    d = pd.read_csv(f).merge(c, on='patient')
    num = d.select_dtypes('number').drop(columns=['pixel_mm'], errors='ignore')
    keep = [k for k in num if num[k].notna().all() and num[k].nunique() > 1
            and not k.startswith(('img_', 'image_', 'int_mask_', 'morph_mask_', 'diag_'))]
    control = [k for k in ('image_voxel_size_x',) if k in num and num[k].nunique() > 1]
    groups = d['pixel_mm'].astype(str)
    stats = []
    for k in control + keep:
        samples = [d.loc[groups == g, k] for g in sorted(groups.unique())]
        H, p = kruskal(*samples)
        p_scale = fligner(*samples).pvalue                # dispersion: ComBat adjusts scale as well as location
        n = len(d)
        stats.append((k, H, p, H / ((n ** 2 - 1) / (n + 1)), p_scale))
    s = pd.DataFrame(stats, columns=['feature', 'H', 'p', 'epsilon_sq', 'p_scale'])
    s['config'] = Path(f).stem.replace('features_', '')
    s['role'] = np.where(s['feature'].isin(control), 'positive control (voxel size)', 'feature')
    s['p_bh'] = np.nan
    is_f = s['role'] == 'feature'
    s.loc[is_f, 'p_bh'] = bh(s.loc[is_f, 'p'].values)          # correction over features only
    s['p_scale_bh'] = np.nan
    s.loc[is_f, 'p_scale_bh'] = bh(s.loc[is_f, 'p_scale'].values)
    s.loc[~is_f, 'p_bh'] = s.loc[~is_f, 'p']
    rows.append(s)
    feat = s[s.role == 'feature']
    ctl = s[s.role != 'feature']
    print(f"{s['config'].iloc[0]:18s} features {len(feat):4d}  significant at q={q}: {(feat.p_bh < q).sum():4d}  "
          f"median epsilon-squared {feat.epsilon_sq.median():.3f}  max {feat.epsilon_sq.max():.3f}  "
          f"control detected: {bool((ctl.p_bh < q).all()) if len(ctl) else 'n/a (constant)'}  "
          f"dispersion differences at q={q}: {(feat.p_scale_bh < q).sum()}")
out = pd.concat(rows, ignore_index=True)
out.to_csv(out_csv, index=False)
fam = out[out.role == 'feature'].assign(family=out.feature.str.split('_').str[0])
sig = fam[fam.p_bh < q]
print(sig.groupby(['config', 'family']).size().unstack(0).fillna(0).astype(int).to_string() if len(sig) else 'no feature significant after correction in any configuration')
