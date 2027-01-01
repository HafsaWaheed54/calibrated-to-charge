"""Palo Alto replay from other starting assumptions, spread 0.4 as in the paper.
Run: python code/09_palo_alto_starting_values.py "ChargePoint Data CY20Q4.csv" """
import sys, math, pathlib, numpy as np, pandas as pd
OUT = pathlib.Path(__file__).resolve().parents[1] / "results/checks"; T = 8
R = pd.read_csv(sys.argv[1], low_memory=False, usecols=lambda c: c not in ("User ID", "Driver Postal Code")); R.columns = [c.strip() for c in R.columns]
R["t0"] = pd.to_datetime(R["Start Date"], format="mixed", errors="coerce"); R["kwh"] = pd.to_numeric(R["Energy (kWh)"], errors="coerce")
R["chg"] = pd.to_timedelta(R["Charging Time (hh:mm:ss)"], errors="coerce").dt.total_seconds() / 3600
R["station"] = R["Station Name"].str.replace("PALO ALTO CA / ", "").str.strip(); R["site"] = R.station.str.replace(r"\s*#?\s*\d+$", "", regex=True); R["fee"] = pd.to_numeric(R["Fee"], errors="coerce").fillna(0)
q = R[(R["Port Type"] == "Level 2") & R.kwh.between(.1, 120) & (R.t0 >= "2016-03-01") & (R.t0 < "2018-02-01")].drop_duplicates().copy(); q["chg"] = q.chg.clip(1 / 60, 24)
days = pd.date_range("2016-03-01", "2018-01-31"); dow = (days.dayofweek >= 5).astype(int)
def grid(key):
    """Energy per day, unit and three-hour block; each session is spread evenly over its charging time."""
    ks = sorted(q[key].unique()); ix = {k: i for i, k in enumerate(ks)}; A = np.zeros((len(days) * T + 80, len(ks))); s = (q.t0 - days[0]).dt.total_seconds().values / 10800; e = s + q.chg.values / 3
    for a, b, k, w in zip(s, e, q[key], q.kwh):
        i = int(a)
        while i < b: A[i, ix[k]] += w * (min(b, i + 1) - max(a, i)) / (b - a); i += 1
    return ks, A[:len(days) * T].reshape(len(days), T, -1).transpose(0, 2, 1)
def prof(Y, idx, tgt):
    out = np.zeros((len(tgt),) + Y.shape[1:])
    for w in (0, 1): out[dow[tgt] == w] = Y[idx[dow[idx] == w]].mean(0)
    return out
TH0 = 1.2 / 2.2; TT = .4 / 2.2**2                                    # assumed share lost and its spread, mapped from 1.2 and 0.4
def replay(Y, ev, H, est=None, known=None, raw=False, al=.1, ga=.03, win=60):
    N = Y.shape[1]; cal = np.arange(ev - 42, ev); mc = prof(Y, np.arange(ev - 98, ev - 42), cal); te = np.arange(ev, ev + H); m = prof(Y, np.arange(ev - 56, ev), te); e = Y[cal] - mc
    V = (e**2).mean(0) + .05 * (e**2).mean((0, 2))[:, None] + 1e-9; K = np.maximum((e.sum(-1)**2).mean(0) / ((e**2).mean(0).sum(-1) + 1e-9), 1); sc = m.mean((0, 2))[None, :, None] + 1e-9
    S = np.concatenate([e / sc, np.zeros((H,) + Y.shape[1:])]); a = np.zeros(N); th = np.full(N, TH0 if known is None else known); zz, zy, pz, py = np.zeros((4, N)); wk = 7 * T * .01 * (mc**2).mean((0, 2)); P, U, TH, E = [], [], [], []
    for d in range(H):
        w = S[max(0, 42 + d - win):42 + d]; Ub = np.zeros((N, T)); h = 1 - th
        for j in range(N):
            s = np.sort(w[:, j].ravel()); n = len(s); lv = 1 - al + a[j]; k = math.ceil((n + 1) * lv - 1e-9)
            c = np.quantile(S[:42, j], 1 - al) if raw else (max(s[-1], .05) * 2**((lv - 1) / ga) if k > n else s[min(max(k - 1, 0), n - 1)]); Ub[j] = np.maximum(m[d, j] + sc[0, j] * c, 0)
        y = Y[te[d]]; P.append(m[d] * h[:, None]); U.append(Ub * h[:, None]); TH.append(th.copy()); im = y / np.maximum(h, .05)[:, None]; miss = im > Ub + 1e-9; E.append(miss)
        a = np.clip(a - ga * (al - miss.mean(1)), -1, al + 20 * ga); S[42 + d] = (im - m[d]) / sc[0]; z, r = -m[d], y - m[d]
        zz += (z * z / V).sum(-1) / K; zy += (z * r / V).sum(-1) / K; pz += (z * z).sum(-1); py += (z * r).sum(-1)
        if est == "nw": th = np.clip((zy + TH0 / TT**2) / (zz + 1 / TT**2), -.5, .95)
        if est == "plain": th = np.clip((py + wk * TH0) / (pz + wk), -.5, .95)
    return dict(P=np.array(P), U=np.array(U), th=np.array(TH), miss=np.array(E), y=Y[te], m=m)
rows = []; ks, Y = grid("site"); ev = days.get_loc("2017-08-01"); ok = ((Y[ev - 98:ev].sum(-1) > 0).mean(0) > .5) & ~np.array(["BRYANT" in k for k in ks]); Y = Y[:, ok]
for b0 in (.35, .76, 1.2, 1.6, 2.0):
    TH0 = b0 / (1 + b0); TT = .4 / (1 + b0)**2
    for H in (28, 84):
        for nm, kw in {"Fixed": {}, "Plain": dict(est="plain"), "No calib.": dict(est="nw", raw=True), "Proposed": dict(est="nw")}.items():
            o = replay(Y, ev, H, **kw); y, P_, U = o["y"], o["P"], o["U"]; e = np.abs(P_.sum(-1) - y.sum(-1)); rows.append(dict(start=b0, days=H, method=nm, error=100 * e.sum() / y.sum(), unmet=100 * np.maximum(y - U, 0).sum() / y.sum(), missed=100 * o["miss"].mean()))
Q = pd.DataFrame(rows); Q.to_csv(OUT / "palo_alto_starting_values.csv", index=False); print(Q.set_index(["start", "days", "method"]).unstack().round(1).to_string())
