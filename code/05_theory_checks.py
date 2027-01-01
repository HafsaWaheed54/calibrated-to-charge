"""Numerical checks of Theorem 3 and Proposition 2. Run: python code/05_theory_checks.py (about ten seconds)."""
import numpy as np
r = np.random.default_rng(0); tau, b0 = .4, 1.2; L = 1 / tau**2
# Theorem 3: 95% limit on all days at once, prices react to the estimate, errors correlated within the day
R, Dn, T = 20000, 200, 8
for snr in (.1, .5, 2):
    for beta in (.4, 1.2, 1.6):
        S, I, bad, bh, kap = np.zeros(R), np.zeros(R), np.zeros(R, bool), np.full(R, b0), 1 + (T - 1) * .3
        for d in range(Dn):
            x = np.clip(.5 * (1.5 + 1 / np.clip(bh, .45, 2.5)), .6, 1.5)[:, None] + .05 * np.sin(np.arange(T))
            z = -snr * (x - 1); e = np.sqrt(.7) * r.standard_normal((R, T)) + np.sqrt(.3) * r.standard_normal((R, 1))
            S += (z * e).sum(1) / kap; I += (z**2).sum(1) / kap; err = (S - (beta - b0) * L) / (I + L); bh = beta + err
            bad |= np.abs(err) > np.sqrt(2 * np.log(np.sqrt(1 + tau**2 * I) / .05) / (I + L)) + abs(beta - b0) * L / (I + L)
        print(f"signal {snr}, true response {beta}: limit crossed in {100 * bad.mean():.2f}% of runs")
# Proposition 2: exact loss without price limits, upper bound with limits
n = 10**6; bt, be = r.uniform(.45, 2.5, (2, n)); A, C = r.uniform(.7, 1.3, n), r.uniform(.05, 1.2, n)
f = lambda x, b: (x - C) * (A + b - b * x); xs = lambda b: C / 2 + .5 + A / (2 * b); cl = lambda x: np.clip(x, .6, 1.5)
th = A**2 * (bt - be)**2 / (4 * bt * be**2)
print("largest error of the formula", np.abs(f(xs(bt), bt) - f(xs(be), bt) - th).max(), "| largest excess with price limits", (f(cl(xs(bt)), bt) - f(cl(xs(be)), bt) - th).max())
