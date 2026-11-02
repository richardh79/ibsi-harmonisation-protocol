"""ComBat harmonisation with a separate fit and apply step (Johnson, Li and Rabinovic 2007; Fortin et al 2017).

Model, per feature g, subject j in batch i:  y_ijg = alpha_g + X_ij beta_g + gamma_ig + delta_ig * eps_ijg
Location (gamma) and scale (delta) batch effects are shrunk by parametric empirical Bayes across features.

Why a separate implementation: the reference package's routine for applying stored estimates to new data
is labelled "under development" and replaces each new subject's covariate effect with the training-set
average, which erases a protected covariate for new subjects. Here the fitted transform keeps each subject's
own covariates, which must therefore be available at the time of application. A batch absent from the fit
cannot be harmonised and raises an error.

fit(Y, batch, X)          Y: features x subjects; batch: labels; X: subjects x covariates (no intercept), or None
apply(model, Y, batch, X) harmonise any subjects from fitted batches
"""
import numpy as np


def _design(batch, X, levels):
    B = np.column_stack([(np.asarray(batch) == lv).astype(float) for lv in levels])
    return B if X is None else np.column_stack([B, np.asarray(X, float)])


def _aprior(g):
    m, s2 = g.mean(), g.var(ddof=1)
    return (2 * s2 + m ** 2) / s2


def _bprior(g):
    m, s2 = g.mean(), g.var(ddof=1)
    return (m * s2 + m ** 3) / s2


def _it_sol(sdat, g_hat, d_hat, g_bar, t2, a, b, conv=1e-4, max_iter=1000):
    n = (~np.isnan(sdat)).sum(axis=1)
    g_old, d_old = g_hat.copy(), d_hat.copy()
    for _ in range(max_iter):
        g_new = (t2 * n * g_hat + d_old * g_bar) / (t2 * n + d_old)
        ssr = ((sdat - g_new[:, None]) ** 2).sum(axis=1)
        d_new = (0.5 * ssr + b) / (n / 2.0 + a - 1.0)
        tiny = np.finfo(float).tiny
        change = max(np.max(np.abs(g_new - g_old) / np.maximum(np.abs(g_old), tiny)),
                     np.max(np.abs(d_new - d_old) / np.maximum(np.abs(d_old), tiny)))
        g_old, d_old = g_new, d_new
        if change < conv:
            break
    return g_new, d_new


def fit(Y, batch, X=None, eb=True):
    Y = np.asarray(Y, float)
    batch = np.asarray(batch).astype(str)
    levels = np.unique(batch)
    n_b = np.array([(batch == lv).sum() for lv in levels])
    if (n_b < 2).any():
        raise ValueError('every batch needs at least two subjects to estimate a scale effect')
    D = _design(batch, X, levels)
    if np.linalg.matrix_rank(D) < D.shape[1]:
        raise ValueError('design is rank deficient: batch and covariates are confounded; stop, do not harmonise')
    n = Y.shape[1]
    beta = np.linalg.solve(D.T @ D, D.T @ Y.T)                      # (n_levels + p) x features
    grand = (n_b / n) @ beta[:len(levels)]                           # weighted batch intercepts
    resid = Y - (D @ beta).T
    var_pooled = (resid ** 2).sum(axis=1) / n
    if (var_pooled <= 0).any():
        raise ValueError('a feature has zero pooled variance; remove constant features before fitting')
    cov_part = 0 if X is None else (np.asarray(X, float) @ beta[len(levels):]).T
    stand_mean = grand[:, None] + cov_part
    s = (Y - stand_mean) / np.sqrt(var_pooled)[:, None]
    g_hat = np.column_stack([s[:, batch == lv].mean(axis=1) for lv in levels])
    d_hat = np.column_stack([s[:, batch == lv].var(axis=1, ddof=1) for lv in levels])
    g_star, d_star = g_hat.copy(), d_hat.copy()
    if eb:
        for k, lv in enumerate(levels):
            g, d = g_hat[:, k], d_hat[:, k]
            g_star[:, k], d_star[:, k] = _it_sol(s[:, batch == lv], g, d, g.mean(), g.var(ddof=1), _aprior(d), _bprior(d))
    return dict(levels=levels, grand=grand, beta_cov=beta[len(levels):], var_pooled=var_pooled,
                gamma=g_star, delta=d_star, n_per_batch=dict(zip(levels, n_b.tolist())), eb=eb,
                has_covariates=X is not None)


def apply(model, Y, batch, X=None):
    Y = np.asarray(Y, float)
    batch = np.asarray(batch).astype(str)
    unknown = sorted(set(batch) - set(model['levels']))
    if unknown:
        raise ValueError(f'batches {unknown} were not in the fit; one subject cannot define a batch; stop or collect a calibration cohort')
    if model['has_covariates'] and X is None:
        raise ValueError('the fit used covariates; the same covariates are required to apply it')
    cov_part = 0 if X is None else (np.asarray(X, float) @ model['beta_cov']).T
    stand_mean = model['grand'][:, None] + cov_part
    sd = np.sqrt(model['var_pooled'])[:, None]
    s = (Y - stand_mean) / sd
    idx = np.array([np.where(model['levels'] == b)[0][0] for b in batch])
    s = (s - model['gamma'][:, idx]) / np.sqrt(model['delta'][:, idx])
    return s * sd + stand_mean
