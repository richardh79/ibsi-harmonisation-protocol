"""Batch-by-covariate support inside every training partition.

Builds repeated, batch-stratified, patient-level K-fold partitions of the eligible cohort and, for each
training fold, reports batch sizes, design rank without covariates and with grade (retrospective sensitivity
covariate, patients with missing grade dropped), the smallest batch-by-grade cell, and whether every validation
batch is represented in training. K and the number of repeats are inputs; the summary states which designs are
estimable in every fold. No outcome is used.

Usage: python partition_support.py <cohort_table.csv> <out_csv> [K] [repeats] [seed]
"""
import sys

import numpy as np
import pandas as pd

table, out_csv = sys.argv[1], sys.argv[2]
K = int(sys.argv[3]) if len(sys.argv) > 3 else 5
R = int(sys.argv[4]) if len(sys.argv) > 4 else 20
seed = int(sys.argv[5]) if len(sys.argv) > 5 else 20261102

c = pd.read_csv(table)
c = c[c['eligible']].reset_index(drop=True)
c['batch'] = c['pixel_mm'].astype(str)
rng = np.random.default_rng(seed)


def folds(df):
    """Batch-stratified assignment: shuffle within each batch, deal patients round-robin into K folds."""
    f = np.empty(len(df), int)
    offset = rng.integers(K)
    for _, idx in df.groupby('batch').indices.items():
        idx = rng.permutation(idx)
        f[idx] = (np.arange(len(idx)) + offset) % K
        offset += len(idx)
    return f


def rank_ok(sub, with_grade):
    if with_grade:
        sub = sub.dropna(subset=['Grade'])
    B = pd.get_dummies(sub['batch']).astype(float).values
    X = B if not with_grade else np.column_stack([B, pd.get_dummies(sub['Grade'], drop_first=True).astype(float).values])
    return bool(np.linalg.matrix_rank(X) == X.shape[1]), sub


rows = []
for r in range(R):
    f = folds(c)
    for k in range(K):
        tr, va = c[f != k], c[f == k]
        sizes = tr['batch'].value_counts()
        ok0, _ = rank_ok(tr, False)
        okg, trg = rank_ok(tr, True)
        cells = pd.crosstab(trg['batch'], trg['Grade'])
        rows.append(dict(repeat=r, fold=k, n_train=len(tr), n_valid=len(va),
                         **{f'train_{b}': int(sizes.get(b, 0)) for b in sorted(c['batch'].unique())},
                         min_train_batch=int(sizes.min()),
                         valid_batches_in_train=bool(set(va['batch']) <= set(tr['batch'])),
                         rank_ok_no_covariates=ok0, rank_ok_with_grade=okg,
                         min_batch_grade_cell=int(cells.values.min()),
                         empty_batch_grade_cells=int((cells.values == 0).sum())))

out = pd.DataFrame(rows)
out.to_csv(out_csv, index=False)
print(f'eligible {len(c)}; batches {c["batch"].value_counts().to_dict()}; K={K}, repeats={R}, folds={len(out)}')
print('training batch size, minimum over folds:', {col: int(out[col].min()) for col in out if col.startswith('train_')})
print('every validation batch present in training, all folds:', bool(out['valid_batches_in_train'].all()))
print('design estimable without covariates, all folds:', bool(out['rank_ok_no_covariates'].all()))
print('design estimable with grade, all folds:', bool(out['rank_ok_with_grade'].all()))
print('folds with an empty batch-by-grade cell:', int((out['empty_batch_grade_cells'] > 0).sum()), 'of', len(out))
print('smallest batch-by-grade cell over folds:', int(out['min_batch_grade_cell'].min()))
