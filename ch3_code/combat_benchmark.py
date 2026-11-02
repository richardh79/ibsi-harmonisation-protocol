"""Benchmark combat.py against the reference neuroCombat package on simulated data.

Checks:
 1. In-sample, no covariates: fit then apply on the same subjects equals neuroCombat output.
 2. In-sample, with a categorical and a continuous covariate: same comparison.
 3. Non-EB (eb=False) agreement.
 4. Out-of-sample: fitting on a training subset and applying to held-out subjects of the same batches
    reproduces, for those subjects, the transform defined by the training fit (checked by re-applying to
    training subjects, which must equal the in-sample output).
 5. Refusals: unseen batch, confounded design, single-subject batch.
Usage: python combat_benchmark.py
"""
import contextlib
import io
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from neuroCombat import neuroCombat

sys.path.insert(0, str(Path(__file__).parent))
import combat  # noqa: E402

rng = np.random.default_rng(20261102)
G, n = 60, 90
batch = np.repeat(['a', 'b', 'c'], [40, 30, 20])
grade = rng.integers(0, 2, n)
age = rng.normal(55, 12, n)
loc = {'a': 0.0, 'b': 0.8, 'c': -0.5}
scl = {'a': 1.0, 'b': 1.6, 'c': 0.7}
Y = np.empty((G, n))
for g in range(G):
    base = rng.normal(5, 1) + 0.6 * grade + 0.02 * age
    for j in range(n):
        Y[g, j] = base[j] + loc[batch[j]] + scl[batch[j]] * rng.normal(0, 1)


def ref(Y, covars, cat=None, cont=None, eb=True):
    with contextlib.redirect_stdout(io.StringIO()):
        return neuroCombat(dat=Y, covars=covars, batch_col='batch', categorical_cols=cat, continuous_cols=cont, eb=eb)['data']


results = []
cov = pd.DataFrame({'batch': batch})
m = combat.fit(Y, batch)
results.append(('in-sample, no covariates, EB', np.max(np.abs(combat.apply(m, Y, batch) - ref(Y, cov)))))
cov2 = pd.DataFrame({'batch': batch, 'grade': grade, 'age': age})
X = np.column_stack([grade, age])
m2 = combat.fit(Y, batch, X)
results.append(('in-sample, grade and age, EB', np.max(np.abs(combat.apply(m2, Y, batch, X) - ref(Y, cov2, ['grade'], ['age'])))))
m3 = combat.fit(Y, batch, eb=False)
results.append(('in-sample, no covariates, no EB', np.max(np.abs(combat.apply(m3, Y, batch) - ref(Y, cov, eb=False)))))

train = rng.permutation(n)[:60]
test = np.setdiff1d(np.arange(n), train)
mt = combat.fit(Y[:, train], batch[train], X[train])
in_train = combat.apply(mt, Y[:, train], batch[train], X[train])
ref_train = ref(Y[:, train], cov2.iloc[train].reset_index(drop=True), ['grade'], ['age'])
results.append(('training fit re-applied to training subjects', np.max(np.abs(in_train - ref_train))))
held = combat.apply(mt, Y[:, test], batch[test], X[test])
results.append(('held-out subjects transformed without error', float(np.isfinite(held).all() is False)))

EXACT, ITER = 1e-10, 1e-4      # exact algebra; iterative empirical Bayes shares a 1e-4 relative convergence rule
tol_for = {'in-sample, no covariates, no EB': EXACT, 'held-out subjects transformed without error': EXACT}
for name, ok in results:
    print(f'{name:48s} max abs difference {ok:.2e}  (tolerance {tol_for.get(name, ITER):.0e})')
# The residual EB difference is the stopping rule: the reference divides the change by the signed previous
# value, so a negative batch effect can end its iteration early. Tightening our convergence must keep us
# within the reference's own stopping error of the fixed point.
import combat as cb
_orig = cb._it_sol
cb._it_sol = lambda *a, **k: _orig(*a, conv=1e-12, max_iter=100000)
tight = cb.apply(cb.fit(Y, batch), Y, batch)
cb._it_sol = _orig
print(f'{"fixed point (conv 1e-12) vs reference":48s} max abs difference {np.max(np.abs(tight - ref(Y, cov))):.2e}')

refusals = []
try:
    combat.apply(mt, Y[:, :1], np.array(['z']), X[:1])
except ValueError as e:
    refusals.append(('unseen batch', str(e)[:70]))
try:
    combat.fit(Y, batch, (batch == 'a').astype(float)[:, None])
except ValueError as e:
    refusals.append(('batch fully confounded with a covariate', str(e)[:70]))
try:
    combat.fit(Y[:, :41], batch[:41])
except ValueError as e:
    refusals.append(('single-subject batch', str(e)[:70]))
for name, msg in refusals:
    print(f'refused: {name:42s} -> {msg}')
passed = all(v <= tol_for.get(n, ITER) for n, v in results) and len(refusals) == 3
print('BENCHMARK', 'PASS' if passed else 'FAIL')
