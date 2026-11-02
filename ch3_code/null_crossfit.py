"""Permuted-batch null for the cross-fitted ComBat results (Methods 3.5, verification step).

Shuffles the batch labels (PERMUTE_SEED 1..N), so no real batch effect exists, and reruns crossfit_combat.py with
the same folds and repeats as the observed run. For each configuration it reports the null distribution of the
quantities the chapter quotes: the median and the largest epsilon-squared before harmonisation (pure chance with
these batch sizes), the same after cross-fitted ComBat (median over repeats of each repeat's median and maximum over features, exactly as
crossfit_combat.py summarises the observed run, with the same 5 folds and 20 repeats), the within-stratum effect sizes
when a covariate is protected, and the number of features whose effect grew.
Usage: python null_crossfit.py <cohort_table.csv> <features_dir> <out_dir> <n_perm> <jobs>
"""
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

table, fdir, out, N, jobs = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5])
out.mkdir(parents=True, exist_ok=True)
here = Path(__file__).parent
CONF = [('native', '0.5', '1', ''), ('native', '0.1', '1', ''), ('native', '0.5', '', ''), ('native', '0.1', '', ''),
        ('native', '0.5', '1', 'Grade')]        # last: grade protected, batch shuffled within grade strata
GRADE_TABLE = str(Path(table).with_name('cohort_table_grade2.csv'))


def run(arg):
    (grid, w, log, cov), seed = arg
    tag = f"{grid}_fbs{w}_{'log1' if log else 'plain'}{'_' + cov if cov else ''}_perm{seed}"
    env = dict(os.environ, PERMUTE_SEED=str(seed), LOG_SKEW=log, COVAR=cov)
    for k in ('LOG_SKEW', 'COVAR'):
        if not env[k]:
            env.pop(k)
    r = subprocess.run([sys.executable, str(here / 'crossfit_combat.py'), GRADE_TABLE if cov else table,
                        str(fdir / f'features_{grid}_fbs{w}.csv'),
                        str(out / tag), '5', '20'], env=env, capture_output=True, text=True)
    return tag, r.returncode, r.stderr[-300:]


tasks = [(c, s) for c in CONF for s in range(1, N + 1)]
with ThreadPoolExecutor(jobs) as ex:
    for tag, code, err in ex.map(run, tasks):
        if code:
            print('FAILED', tag, err)

rows = []
for (grid, w, log, cov), s in tasks:
    tag = f"{grid}_fbs{w}_{'log1' if log else 'plain'}{'_' + cov if cov else ''}_perm{s}"
    pf = pd.read_csv(out / f'{tag}_per_feature.csv')
    rp = pd.read_csv(out / f'{tag}_repeats.csv')
    rows.append(dict(config=f"{grid} {w} SUV {'log' if log else 'plain'}{' ' + cov if cov else ''}", seed=s,
                     n_disp=float(rp.n_dispersion.median()),
                     raw_median=pf.eps_raw.median(), raw_max=pf.eps_raw.max(),
                     # same aggregation as crossfit_combat.py's summary: median over repeats of each repeat's
                     # median and maximum over features
                     cf_median=rp.eps_median.median(), cf_max=rp.eps_max.median(),
                     **({k: rp[k].median() for k in rp if k.startswith(('eps_within', 'disp_within'))}),
                     n_worse=int(pf.worsened.sum())))
d = pd.DataFrame(rows)
d.to_csv(out / 'null_summary_runs.csv', index=False)
q = d.groupby('config').agg(lambda v: f'{np.median(v):.3f} [{np.percentile(v, 5):.3f}, {np.percentile(v, 95):.3f}]')
q = q.drop(columns='seed')
q.to_csv(out / 'null_summary.csv')
print(f'{N} permutations per configuration; median [5th, 95th percentile] over permutations')
print(q.to_string())
