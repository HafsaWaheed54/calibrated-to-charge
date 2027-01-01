"""Section 8.9: replay of the fee introduction in Palo Alto on 1 August 2017 (Table 9, Figure 8).
Run: python code/06_palo_alto_replay.py "ChargePoint Data CY20Q4.csv" """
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
ME = {"No reaction": dict(known=0.), "Fixed 1.2": {}, "Plain": dict(est="plain"), "No calib.": dict(est="nw", raw=True), "Proposed": dict(est="nw")}
rows, SAVE = [], {}
for lvl in ("site", "station"):
    ks, Y = grid(lvl)
    for en in ("2017-08-01", "2016-08-01"):
        ev = days.get_loc(en); act = (Y[ev - 98:ev].sum(-1) > 0).mean(0); ok = (act > (.3 if lvl == "station" else .5)) & (Y[ev - 98:ev - 42].sum((0, 2)) > 0); br = np.array(["BRYANT" in k for k in ks])
        for sn, sel in (("main", ok & ~br), ("with Bryant", ok)):
            for H in (28, 84):
                for nm, kw in ME.items():
                    o = SAVE[lvl, en, sn, H, nm] = replay(Y[:, sel], ev, H, **kw); y, P, U = o["y"], o["P"], o["U"]; tot = y.sum()
                    rows.append(dict(level=lvl, start=en, sites=sn, days=H, method=nm, units=int(sel.sum()), error=100 * np.abs(P.sum(-1) - y.sum(-1)).sum() / tot, unmet=100 * np.maximum(y - U, 0).sum() / tot, missed=100 * o["miss"].mean(), demand_lost=100 * (1 - tot / o["m"].sum())))
Q = pd.DataFrame(rows); Q.to_csv(OUT / "palo_alto_replay.csv", index=False); print(Q[(Q.sites == "main") & (Q.level == "site")].round(1).to_string())
rg = np.random.default_rng(0)
def ci(x, y, n=4000, b=7):
    nb = math.ceil(len(x) / b); i = (rg.integers(0, len(x) - b + 1, (n, nb))[..., None] + np.arange(b)).reshape(n, -1)[:, :len(x)]; return [100 * x.sum() / y.sum(), *np.percentile(100 * x[i].sum(1) / y[i].sum(1), [2.5, 97.5])]
er = lambda o: np.abs(o["P"].sum(-1) - o["y"].sum(-1)); um = lambda o: np.maximum(o["y"] - o["U"], 0).sum(-1); cr = []
for lvl in ("site", "station"):
    for en in ("2017-08-01", "2016-08-01"):
        for H in (28, 84):
            g = lambda n: SAVE[lvl, en, "main", H, n]; y = g("Proposed")["y"].sum(-1)
            for a, b, f, t in (("Proposed", "Fixed 1.2", er, "error"), ("Proposed", "Plain", er, "error"), ("Proposed", "No calib.", um, "unmet"), ("Proposed", "Fixed 1.2", um, "unmet")):
                d = f(g(a)) - f(g(b)); v = ci(d.sum(1), y.sum(1)); cr.append(dict(level=lvl, start=en, days=H, comparison=f"{a} - {b}", measure=t, difference=v[0], low=v[1], high=v[2], better_at=int((d.sum(0) < 0).sum()), units=d.shape[1]))
pd.DataFrame(cr).to_csv(OUT / "palo_alto_differences.csv", index=False)
o, c, f = [SAVE["site", a, "main", 84, n] for a, n in (("2017-08-01", "Proposed"), ("2016-08-01", "Proposed"), ("2017-08-01", "Fixed 1.2"))]
pd.DataFrame(dict(day=np.arange(1, 85), actual_kwh=o["y"].sum((1, 2)), no_reaction_kwh=o["m"].sum((1, 2)), fixed_kwh=f["P"].sum((1, 2)), proposed_kwh=o["P"].sum((1, 2)), share_median_2017=np.median(o["th"], 1), share_low_2017=o["th"].min(1), share_high_2017=o["th"].max(1), share_median_2016=np.median(c["th"], 1), share_low_2016=c["th"].min(1), share_high_2016=c["th"].max(1))).to_csv(OUT / "figure_8_data.csv", index=False)
