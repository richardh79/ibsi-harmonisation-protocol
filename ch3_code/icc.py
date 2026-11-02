"""Intraclass correlation with confidence intervals (Shrout and Fleiss 1979; McGraw and Wong 1996).

icc_1_1(Y)  one-way random effects, single measurement: subjects are random, and the repeated values of a subject
            (here perturbed versions) are exchangeable with no common column effect. Used for perturbation robustness.
icc_a_1(Y)  two-way model, absolute agreement, single measurement: each column is a fixed, named condition (here two
            target definitions), and a systematic shift between columns lowers agreement. Used for target comparison.
Y is subjects x measurements, complete. Each returns (icc, lower, upper) for the stated two-sided confidence level.
Benchmark: python icc.py reproduces the Shrout and Fleiss (1979) six-subject, four-judge example.
"""
import numpy as np
from scipy.stats import f as fdist


def _anova(Y):
    Y = np.asarray(Y, float)
    n, k = Y.shape
    grand = Y.mean()
    ssr = k * ((Y.mean(axis=1) - grand) ** 2).sum()
    ssc = n * ((Y.mean(axis=0) - grand) ** 2).sum()
    sst = ((Y - grand) ** 2).sum()
    return n, k, ssr, ssc, sst


def icc_1_1(Y, conf=0.95):
    n, k, ssr, _, sst = _anova(Y)
    msb = ssr / (n - 1)
    msw = (sst - ssr) / (n * (k - 1))
    if msw == 0:
        return 1.0, 1.0, 1.0
    icc = (msb - msw) / (msb + (k - 1) * msw)
    F = msb / msw
    a = (1 - conf) / 2
    fl = F / fdist.ppf(1 - a, n - 1, n * (k - 1))
    fu = F * fdist.ppf(1 - a, n * (k - 1), n - 1)
    return icc, (fl - 1) / (fl + k - 1), (fu - 1) / (fu + k - 1)


def icc_a_1(Y, conf=0.95):
    n, k, ssr, ssc, sst = _anova(Y)
    msr = ssr / (n - 1)
    msc = ssc / (k - 1)
    mse = (sst - ssr - ssc) / ((n - 1) * (k - 1))
    denom = msr + (k - 1) * mse + k * (msc - mse) / n
    if denom == 0:
        return 1.0, 1.0, 1.0
    icc = (msr - mse) / denom
    if icc >= 1 or mse == 0:
        return icc, np.nan, np.nan
    a = k * icc / (n * (1 - icc))
    b = 1 + k * icc * (n - 1) / (n * (1 - icc))
    v = (a * msc + b * mse) ** 2 / ((a * msc) ** 2 / (k - 1) + (b * mse) ** 2 / ((n - 1) * (k - 1)))
    al = (1 - conf) / 2
    fl = fdist.ppf(1 - al, n - 1, v)
    fu = fdist.ppf(1 - al, v, n - 1)
    lower = n * (msr - fl * mse) / (fl * (k * msc + (k * n - k - n) * mse) + n * msr)
    upper = n * (fu * msr - mse) / (k * msc + (k * n - k - n) * mse + n * fu * msr)
    return icc, lower, upper


if __name__ == '__main__':
    SF = np.array([[9, 2, 5, 8], [6, 1, 3, 2], [8, 4, 6, 8], [7, 1, 2, 6], [10, 5, 6, 9], [6, 2, 4, 7]], float)
    # published: ICC(1,1) 0.17; ICC(2,1) i.e. A,1 0.29 (Shrout and Fleiss 1979, Table 4)
    # confidence limits as printed by the psych package for the same data: ICC1 -0.13 to 0.72; ICC2 0.019 to 0.76
    r1, ra = icc_1_1(SF), icc_a_1(SF)
    print('ICC(1,1) %.3f [%.3f, %.3f]   expected 0.17 [-0.13, 0.72]' % r1)
    print('ICC(A,1) %.3f [%.3f, %.3f]   expected 0.29 [0.019, 0.76]' % ra)
    ok = (abs(r1[0] - 0.166) < 0.005 and abs(r1[1] + 0.13) < 0.01 and abs(r1[2] - 0.72) < 0.01
          and abs(ra[0] - 0.290) < 0.005 and abs(ra[1] - 0.019) < 0.005 and abs(ra[2] - 0.76) < 0.01)
    print('BENCHMARK', 'PASS' if ok else 'FAIL')
