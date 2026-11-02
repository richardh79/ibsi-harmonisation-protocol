"""Perturbation robustness and target-definition sensitivity of the worked-case features (Methods 3.3, 3.4).

robust <perturbed_csv> <out_csv> [threshold]
    Per feature: ICC(1,1) across the perturbed versions of each patient with its 95% confidence interval, classed
    robust if the lower bound reaches the threshold, non-robust if the upper bound falls below it, otherwise
    indeterminate (the rule of Zwanenburg et al 2019; the threshold is an input, recorded, not a default).
    Absolute error is reported first: the within-patient SD pooled over patients, and for strictly positive
    features the within-patient coefficient of variation. Perturbed versions of one patient are not independent
    patients; the ICC treats them as repeated measurements of one subject.
    Also writes <out>_size.csv: per patient, lesion volume and the within-patient SD of each feature, scaled by
    the cohort SD, for the size-dependence figure.
target <mass_csv> <oedema_csv> <out_csv>
    Paired comparison of two target definitions in the patients carrying both: ICC(A,1) (two-way, the two targets
    as fixed conditions, absolute agreement), median relative difference, and a Wilcoxon signed-rank test with
    Benjamini-Hochberg control. This measures what the choice of target does to a feature, not observer variability.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

sys.path.insert(0, str(Path(__file__).parent))
from icc import icc_1_1, icc_a_1  # noqa: E402

SKIP = ('img_', 'image_', 'int_mask_', 'morph_mask_', 'diag_', 'sample_')


def feature_columns(d):
    num = d.select_dtypes('number')
    return [k for k in num if not k.startswith(SKIP) and num[k].notna().all() and num[k].nunique() > 1]


def bh(p):
    p = np.asarray(p, float)
    o = np.argsort(p)
    adj = np.empty_like(p)
    adj[o] = np.minimum.accumulate((p[o] * len(p) / np.arange(1, len(p) + 1))[::-1])[::-1]
    return np.minimum(adj, 1)


def robust(pcsv, out_csv, thr):
    d = pd.read_csv(pcsv)
    feats = feature_columns(d)
    d['_rep'] = d.groupby('patient').cumcount()
    k = d.groupby('patient').size()
    if k.nunique() != 1:
        sys.exit(f'unequal perturbations per patient: {k.value_counts().to_dict()}')
    rows = []
    for f in feats:
        Y = d.pivot(index='patient', columns='_rep', values=f).to_numpy(float)
        icc, lo, up = icc_1_1(Y)
        wsd = np.sqrt(Y.var(axis=1, ddof=1).mean())
        wcv = np.sqrt((Y.var(axis=1, ddof=1) / Y.mean(axis=1) ** 2).mean()) if (Y > 0).all() else np.nan
        cls = 'robust' if lo >= thr else ('non-robust' if up < thr else 'indeterminate')
        rows.append(dict(feature=f, family=f.split('_')[0], icc=icc, ci_lower=lo, ci_upper=up, robustness=cls,
                         within_sd=wsd, within_sd_over_cohort_sd=wsd / Y.mean(axis=1).std(ddof=1), wcv=wcv))
    r = pd.DataFrame(rows)
    r.to_csv(out_csv, index=False)
    size = d.groupby('patient').agg(volume_ml=('morph_volume', lambda v: v.mean() / 1000))
    sd = d.groupby('patient')[feats].std(ddof=1) / d.groupby('patient')[feats].mean().std(ddof=1)
    size.join(sd).to_csv(str(out_csv).replace('.csv', '_size.csv'))
    print(f'{Path(pcsv).name}: {d.patient.nunique()} patients x {k.iloc[0]} perturbed versions, {len(feats)} features, '
          f'ICC(1,1), threshold {thr} on the 95% CI')
    print(r.robustness.value_counts().to_string())
    print(pd.crosstab(r.family, r.robustness).to_string())
    print('median within-patient CV (positive features): %.3f' % r.wcv.median())


def target(mcsv, ecsv, out_csv):
    m, e = pd.read_csv(mcsv), pd.read_csv(ecsv)
    both = sorted(set(m.patient) & set(e.patient))
    m = m.set_index('patient').loc[both]
    e = e.set_index('patient').loc[both]
    feats = [f for f in feature_columns(m.reset_index()) if f in feature_columns(e.reset_index())]
    rows = []
    for f in feats:
        a, b = m[f].to_numpy(float), e[f].to_numpy(float)
        icc, lo, up = icc_a_1(np.column_stack([a, b]))
        rel = (b - a) / np.abs(a) if (a != 0).all() else np.full_like(a, np.nan)
        p = wilcoxon(a, b).pvalue if (a != b).any() else 1.0
        rows.append(dict(feature=f, family=f.split('_')[0], icc_a1=icc, ci_lower=lo, ci_upper=up,
                         median_rel_diff=np.median(rel), p=p))
    r = pd.DataFrame(rows)
    r['p_bh'] = bh(r.p)
    r.to_csv(out_csv, index=False)
    print(f'{len(both)} patients with both targets, {len(feats)} features; ICC(A,1), mass versus oedema-inclusive')
    print('features differing at q=0.05: %d of %d' % ((r.p_bh < 0.05).sum(), len(r)))
    print('ICC(A,1) median %.2f; lower bound >= 0.90 in %d features' % (r.icc_a1.median(), (r.ci_lower >= 0.9).sum()))
    print(r[r.feature.isin(['morph_volume', 'stat_mean', 'stat_max', 'stat_p90', 'cm_contrast_d1_3d_v_mrg_fbs_w0.5',
                            'szm_zs_var_3d_fbs_w0.5'])].round(3).to_string(index=False))


if __name__ == '__main__':
    if sys.argv[1] == 'robust':
        robust(sys.argv[2], sys.argv[3], float(sys.argv[4]) if len(sys.argv) > 4 else 0.90)
    elif sys.argv[1] == 'target':
        target(sys.argv[2], sys.argv[3], sys.argv[4])
    else:
        sys.exit(__doc__)
