"""ComBat with known truth (Figure 4 data). Every number is simulated; nothing is patient data.

Generative model per feature g, subject j in batch b:  y = mu_g + beta_g * z_j + gamma_bg + delta_bg * e_j,
with z a binary biological covariate (a stand-in for tumour grade) and e standard normal, so effects are in units of
the residual SD before batch scaling (delta of 0.6 to 1.6 rescales it per batch). Half the features carry a
true biological effect beta = BETA (in units of the within-batch SD), half carry none. Batch effects gamma and
delta are drawn per feature. ComBat (combat.py) is fitted on a training sample and applied to an independent test
sample drawn from the same model, as the chapter's protocol requires; the results are scored on the test sample.

Scenarios
  supported         z prevalence equal in every batch; ComBat with z as protected covariate
  imbalanced        z prevalence differs by batch (PREV_IMB); ComBat with z protected, and without it
  violated          batch shift is larger in z = 1 than in z = 0 (an interaction ComBat does not model)
  confounded        z = 1 only in one batch; the design is rank deficient, ComBat refuses (stop), and the
                    analyst who drops z to make it run is shown for contrast
  no_batch          no technical effect at all; ComBat must not create a batch effect or move the biology
Scores (test sample, median over replicates)
  bio_error         median over all features of |estimated z effect - true z effect|, in within-batch SD units
                    (0 = biology recovered exactly; batch contamination and erased biology both raise it)
  bio_ratio         mean estimated / true z effect over the features with a true effect (1 = preserved)
  batch_eps2        median epsilon-squared for batch over all features, pooled over z
  batch_eps2_cond   the same computed within z = 0 and within z = 1 and averaged: a conditional effect size,
                    which exposes a batch effect that differs by z and cancels in the pooled test
  The null floor of epsilon-squared is not zero; the no_batch scenario shows it for this sample size.
Usage: python simulate_combat.py <out_csv> [replicates] [seed]
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import kruskal

sys.path.insert(0, str(Path(__file__).parent))
import combat  # noqa: E402

N_PER, B, G, BETA = 30, 3, 40, 0.8
PREV_EQ, PREV_IMB = [0.5, 0.5, 0.5], [0.8, 0.5, 0.2]
GAMMA_SD, DELTA = 0.8, [0.6, 1.0, 1.6]
out_csv = sys.argv[1]
R = int(sys.argv[2]) if len(sys.argv) > 2 else 200
rng = np.random.default_rng(int(sys.argv[3]) if len(sys.argv) > 3 else 20261102)
beta = np.r_[np.full(G // 2, BETA), np.zeros(G - G // 2)]


def draw(prev, gamma, delta, scenario):
    batch = np.repeat(np.arange(B), N_PER)
    if scenario == 'confounded':
        z = (batch == B - 1).astype(float)
    else:
        z = np.concatenate([rng.permutation(np.r_[np.ones(round(p * N_PER)), np.zeros(N_PER - round(p * N_PER))])
                            for p in prev])
    e = rng.standard_normal((G, len(z)))
    shift = gamma[:, batch]
    if scenario == 'violated':
        shift = shift * (1 + 1.5 * z)                    # batch shift 2.5 times larger when z = 1
    if scenario == 'no_batch':
        shift, scale = 0.0, 1.0
    else:
        scale = delta[:, batch]
    Y = 10 + beta[:, None] * z + shift + scale * e
    return Y, batch.astype(str), z


def eps2(Y, batch):
    n = Y.shape[1]
    return np.median([kruskal(*[r[batch == b] for b in np.unique(batch)])[0] / ((n ** 2 - 1) / (n + 1)) for r in Y])


def eps2_cond(Y, batch, z):
    vals = [eps2(Y[:, z == v], batch[z == v]) for v in (0, 1) if len(np.unique(batch[z == v])) > 1]
    return np.mean(vals) if vals else np.nan


def score(Y, batch, z):
    est = Y[:, z == 1].mean(axis=1) - Y[:, z == 0].mean(axis=1)
    return dict(bio_error=np.median(np.abs(est - beta)), bio_ratio=np.mean(est[:G // 2] / BETA),
                batch_eps2=eps2(Y, batch), batch_eps2_cond=eps2_cond(Y, batch, z))


rows = []
for r in range(R):
    gamma = rng.normal(0, GAMMA_SD, (G, B))
    delta = np.sqrt(rng.choice(DELTA, (G, B)) ** 2)
    for scen in ('supported', 'imbalanced', 'violated', 'confounded', 'no_batch'):
        prev = PREV_IMB if scen == 'imbalanced' else PREV_EQ
        Ytr, btr, ztr = draw(prev, gamma, delta, scen)
        Yte, bte, zte = draw(prev, gamma, delta, scen)
        rows.append(dict(rep=r, scenario=scen, method='unharmonised', status='ok', **score(Yte, bte, zte)))
        for method, use_z in (('ComBat, z protected', True), ('ComBat, z omitted', False)):
            try:
                m = combat.fit(Ytr, btr, ztr[:, None] if use_z else None)
                H = combat.apply(m, Yte, bte, zte[:, None] if use_z else None)
                rows.append(dict(rep=r, scenario=scen, method=method, status='ok', **score(H, bte, zte)))
            except ValueError as err:
                rows.append(dict(rep=r, scenario=scen, method=method, status='refused: ' + str(err).split(';')[0],
                                 bio_error=np.nan, bio_ratio=np.nan, batch_eps2=np.nan, batch_eps2_cond=np.nan))

d = pd.DataFrame(rows)
d.to_csv(out_csv, index=False)
s = d.groupby(['scenario', 'method', 'status'], sort=False).agg(
    n=('rep', 'size'), bio_error=('bio_error', 'median'), err_q05=('bio_error', lambda v: v.quantile(.05)),
    err_q95=('bio_error', lambda v: v.quantile(.95)), bio_ratio=('bio_ratio', 'median'),
    batch_eps2=('batch_eps2', 'median'), batch_eps2_cond=('batch_eps2_cond', 'median')).reset_index()
s['status'] = s['status'].str.replace('refused: design is rank deficient: batch and covariates are confounded',
                                      'refused (rank deficient)')
s.to_csv(out_csv.replace('.csv', '_summary.csv'), index=False)
print(f'{R} replicates; {B} batches x {N_PER} subjects, train and independent test; {G} features, '
      f'true effect {BETA} SD in half')
print(s.round(3).to_string(index=False))
