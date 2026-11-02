"""Cross-fitted ComBat on the worked-case features (Methods 3.5, harmonisation and verification steps).

For each repeat, patients are split into K batch-stratified folds; ComBat (batch only, the design supported in
every fold by partition_support.py) is fitted on K-1 folds and applied to the held-out fold, so every patient's
harmonised value comes from a model that never saw that patient. Pooled out-of-fold values are compared with the
unharmonised values on batch effect size (epsilon-squared), and the size of the change per patient is reported.
The same partition generator as partition_support.py is used. Features are those non-constant and non-empty.
Optional log transform: with LOG_SKEW=<threshold>, features that are strictly positive in the training fold and whose
skewness there exceeds the threshold (right skew only; a log makes left skew worse) are harmonised on the log scale and transformed back. A held-out
value at or below zero cannot be logged; that value is harmonised instead by a plain ComBat fit on the original
scale from the same training fold, and every such fallback is counted. No value is altered. The threshold
is a declared screening choice, recorded in the output, not a recommended value.
Optional protected covariate: with COVAR=<column>, that column of the cohort table is coded as an indicator of
its first level in sorted order, patients missing it are dropped, and it is protected in every fit and apply.
The run then also reports how well the covariate contrast survives: the median over features of the absolute
standardised difference between the two covariate groups, before and after harmonisation.
Usage: python crossfit_combat.py <cohort_table.csv> <features_csv> <out_prefix> [K] [repeats] [seed]
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import fligner, kruskal

sys.path.insert(0, str(Path(__file__).parent))
import combat  # noqa: E402

table, fcsv, prefix = sys.argv[1], sys.argv[2], sys.argv[3]
K = int(sys.argv[4]) if len(sys.argv) > 4 else 5
R = int(sys.argv[5]) if len(sys.argv) > 5 else 20
seed = int(sys.argv[6]) if len(sys.argv) > 6 else 20261102
import os
LOG_SKEW = float(os.environ['LOG_SKEW']) if os.environ.get('LOG_SKEW') else None
rng = np.random.default_rng(seed)

c = pd.read_csv(table)
COVAR = os.environ.get('COVAR')
c = c[c['eligible']][['patient', 'pixel_mm'] + ([COVAR] if COVAR else [])].dropna()
d = pd.read_csv(fcsv).merge(c, on='patient').reset_index(drop=True)
num = d.select_dtypes('number').drop(columns=['pixel_mm'] + ([COVAR] if COVAR and COVAR in d.select_dtypes('number') else []))
feats = [k for k in num if num[k].notna().all() and num[k].nunique() > 1
         and not k.startswith(('img_', 'image_', 'int_mask_', 'morph_mask_', 'diag_'))]
Y = d[feats].to_numpy(float).T                       # features x patients
batch = d['pixel_mm'].astype(str).to_numpy()
Xc = None
UNPROT = bool(os.environ.get('COVAR_UNPROTECTED'))   # measure the contrast without protecting it
if COVAR:
    first = sorted(d[COVAR].astype(str).unique())[0]
    Xc = (d[COVAR].astype(str) == first).astype(float).to_numpy()[:, None]
if os.environ.get('PERMUTE_SEED'):                     # null: no real batch effect
    _prng = np.random.default_rng(int(os.environ['PERMUTE_SEED']))
    if Xc is None:
        batch = _prng.permutation(batch)
    else:                                              # shuffle within covariate strata, keeping its imbalance
        batch = batch.copy()
        for v in (0.0, 1.0):
            idx = np.where(Xc[:, 0] == v)[0]
            batch[idx] = _prng.permutation(batch[idx])


def folds():
    f = np.empty(len(batch), int)
    offset = rng.integers(K)
    for lv in np.unique(batch):
        idx = rng.permutation(np.where(batch == lv)[0])
        f[idx] = (np.arange(len(idx)) + offset) % K
        offset += len(idx)
    return f


def eps2(M):
    n = M.shape[1]
    return np.array([kruskal(*[row[batch == lv] for lv in np.unique(batch)])[0] / ((n ** 2 - 1) / (n + 1)) for row in M])


def eps2_within(M):
    """Median over features of epsilon-squared for batch inside each covariate stratum (strata with one batch skipped)."""
    out = {}
    for v in (0.0, 1.0):
        idx = Xc[:, 0] == v
        b = batch[idx]
        lv = [l for l in np.unique(b) if (b == l).sum() > 0]
        if len(lv) < 2:
            continue
        n = idx.sum()
        e = np.array([kruskal(*[row[idx][b == l] for l in lv])[0] / ((n ** 2 - 1) / (n + 1)) for row in M])
        out[int(v)] = e
    return out


def n_disp_within(M, q=0.05):
    """Per covariate stratum: number of features with a Fligner-Killeen dispersion difference between batches, BH
    within the stratum. Batches with fewer than 2 patients in a stratum are left out of that stratum's test."""
    out = {}
    for v in (0.0, 1.0):
        idx = Xc[:, 0] == v
        b = batch[idx]
        lv = [l for l in np.unique(b) if (b == l).sum() >= 2]
        if len(lv) < 2:
            continue
        p = np.array([fligner(*[row[idx][b == l] for l in lv]).pvalue for row in M])
        o = np.argsort(p)
        adj = np.empty_like(p)
        adj[o] = np.minimum.accumulate((p[o] * len(p) / np.arange(1, len(p) + 1))[::-1])[::-1]
        out[int(v)] = int((adj < q).sum())
    return out


def n_disp(M, q=0.05):
    p = np.array([fligner(*[row[batch == lv] for lv in np.unique(batch)]).pvalue for row in M])
    o = np.argsort(p)
    adj = np.empty_like(p)
    adj[o] = np.minimum.accumulate((p[o] * len(p) / np.arange(1, len(p) + 1))[::-1])[::-1]
    return int((adj < q).sum())


def contrast(M):
    g = Xc[:, 0] == 1
    sd = np.sqrt((M[:, g].var(axis=1, ddof=1) + M[:, ~g].var(axis=1, ddof=1)) / 2)
    return float(np.median(np.abs(M[:, g].mean(axis=1) - M[:, ~g].mean(axis=1)) / sd))


raw_eps = eps2(Y)
reps, fails, per_feat, floored = [], 0, [], 0
for r in range(R):
    f = folds()
    H = np.full_like(Y, np.nan)
    for k in range(K):
        tr, va = f != k, f == k
        try:
            Z = Y.copy()
            logged = np.zeros(len(Y), bool)
            if LOG_SKEW is not None:
                from scipy.stats import skew as _sk
                # eligibility is learned from the training fold only (strictly positive there, skewed there);
                # a held-out value at or below zero is floored at the feature's smallest training value, a
                # training-only parameter, and every floored value is counted
                logged = (Y[:, tr].min(axis=1) > 0) & (_sk(Y[:, tr], axis=1) > LOG_SKEW)
                Z[logged] = np.log(np.where(Y[logged] > 0, Y[logged], 1.0))   # placeholder where <= 0, replaced below
            Xp = None if (Xc is None or UNPROT) else Xc
            m = combat.fit(Z[:, tr], batch[tr], None if Xp is None else Xp[tr])
            out_va = combat.apply(m, Z[:, va], batch[va], None if Xp is None else Xp[va])
            out_va[logged] = np.exp(out_va[logged])
            bad = logged[:, None] & (Y[:, va] <= 0)
            if bad.any():                                   # out-of-domain held-out values: plain fit, same fold
                mp = combat.fit(Y[:, tr], batch[tr], None if Xp is None else Xp[tr])
                plain_va = combat.apply(mp, Y[:, va], batch[va], None if Xp is None else Xp[va])
                out_va[bad] = plain_va[bad]
                floored += int(bad.sum())
            H[:, va] = out_va
        except ValueError:
            fails += 1
    if np.isnan(H).any():
        continue
    e = eps2(H)
    per_feat.append(e)
    rel_change = np.abs(H - Y) / (np.std(Y, axis=1, ddof=1)[:, None])
    rec = dict(repeat=r, eps_median=float(np.median(e)), eps_max=float(np.max(e)),
               change_median_sd=float(np.median(rel_change)), n_dispersion=n_disp(H))
    if Xc is not None:
        rec['covar_contrast'] = contrast(H)
        for v, e_s in eps2_within(H).items():
            rec[f'eps_within{v}_median'] = float(np.median(e_s))
            rec[f'eps_within{v}_max'] = float(np.max(e_s))
        for v, k_s in n_disp_within(H).items():
            rec[f'disp_within{v}'] = k_s
    reps.append(rec)
rep = pd.DataFrame(reps)

full = combat.apply(combat.fit(Y, batch, None if UNPROT else Xc), Y, batch, None if UNPROT else Xc)                 # in-sample, for contrast only
summary = pd.DataFrame([
    dict(data='unharmonised', eps_median=np.median(raw_eps), eps_max=raw_eps.max()),
    dict(data='ComBat in-sample (fit and apply on all; optimistic)', eps_median=np.median(eps2(full)), eps_max=eps2(full).max()),
    dict(data=f'ComBat cross-fitted, {K}-fold x {len(rep)} repeats, median over repeats',
         eps_median=rep.eps_median.median(), eps_max=rep.eps_max.median()),
])
summary.to_csv(f'{prefix}_summary.csv', index=False)
rep.to_csv(f'{prefix}_repeats.csv', index=False)
from scipy.stats import skew
pf = pd.DataFrame(dict(feature=feats, eps_raw=raw_eps, eps_crossfit_median=np.median(np.array(per_feat), axis=0),
                       skewness=skew(Y, axis=1)))
pf['worsened'] = pf['eps_crossfit_median'] > pf['eps_raw']
pf.to_csv(f'{prefix}_per_feature.csv', index=False)
print(f'features {len(feats)}, patients {Y.shape[1]}, batches {dict(zip(*np.unique(batch, return_counts=True)))}; '
      f'failed fold fits {fails}')
print(summary.round(4).to_string(index=False))
print(f'median per-patient change after cross-fitted ComBat: {rep.change_median_sd.median():.3f} feature SDs')
print(f'features with a dispersion difference (Fligner-Killeen, BH q 0.05): {n_disp(Y)} before, '
      f'{int(rep.n_dispersion.median())} after cross-fitted ComBat (median over repeats)')
print(f'log transform for skewness > {LOG_SKEW}, eligibility from training folds; held-out values harmonised by the plain fallback: {floored}' if LOG_SKEW is not None else 'no transform')
if Xc is not None:
    print(('UNPROTECTED ' if UNPROT else '') + f'protected covariate {COVAR} (indicator of {first!r}): median standardised contrast '
          f'{contrast(Y):.3f} before, {rep.covar_contrast.median():.3f} after cross-fitted ComBat')
    for v, e_s in eps2_within(Y).items():
        print(f'  within stratum {COVAR}={v}: epsilon-squared median {np.median(e_s):.3f}, max {e_s.max():.3f} before; '
              f'{rep[f"eps_within{v}_median"].median():.3f} and {rep[f"eps_within{v}_max"].median():.3f} after '
              f'(median over repeats)')
    for v, k_s in n_disp_within(Y).items():
        print(f'  within stratum {COVAR}={v}: dispersion differences (Fligner-Killeen, BH q 0.05) {k_s} before, '
              f'{rep[f"disp_within{v}"].median():.0f} after (median over repeats)')
if os.environ.get('PERMUTE_SEED'):
    print('BATCH LABELS PERMUTED (null run), seed', os.environ['PERMUTE_SEED'])
print(f'features whose batch effect grew after cross-fitted ComBat: {int(pf.worsened.sum())} of {len(pf)}')
print(pf.sort_values('eps_crossfit_median', ascending=False).head(5).round(3).to_string(index=False))
