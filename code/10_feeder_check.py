"""Section 8.11: net load of the charging sites on the IEEE 33-bus test feeder.
Run: python code/10_feeder_check.py results/ten_seed_robustness_run/grid_load_workplace.npz results/ten_seed_robustness_run/grid_load_urbanev.npz [output folder]"""
import sys, pathlib, numpy as np, pandas as pd, pandapower as pp, pandapower.networks as pn
FILES = [a for a in sys.argv[1:] if a.endswith(".npz")]; REST = [a for a in sys.argv[1:] if not a.endswith(".npz")]; g = {k: z[k] for z in map(np.load, FILES) for k in z.files}
OUT = pathlib.Path(REST[0]) if REST else pathlib.Path(__file__).resolve().parents[1] / "results/checks"
net = pn.case33bw(); pp.runpp(net); vref = net.res_bus.vm_pu.values.copy(); P0 = np.zeros(33); Q0 = np.zeros(33); P0[net.load.bus] = net.load.p_mw; Q0[net.load.bus] = net.load.q_mvar
L = net.line[net.line.in_service]; Zb = 12.66**2; par = np.full(33, -1); z = np.zeros(33, complex); adj = {}
for a, b, r, x, l in zip(L.from_bus, L.to_bus, L.r_ohm_per_km, L.x_ohm_per_km, L.length_km): adj.setdefault(a, []).append((b, (r + 1j * x) * l / Zb)); adj.setdefault(b, []).append((a, (r + 1j * x) * l / Zb))
order = [0]; seen = {0}
for a in order:
    for b, w in adj.get(a, []):
        if b not in seen: seen.add(b); par[b] = a; z[b] = w; order.append(b)
assert len(order) == 33
def flow(p):
    """Backward-forward sweep; p: (n, 33) MW of net charging load. Returns voltages, losses (MW) and slack import (MW)."""
    s = p + P0 + 1j * Q0; v = np.ones_like(s)
    for _ in range(60):
        I = np.conj(s / v)
        for b in order[:0:-1]: I[:, par[b]] = I[:, par[b]] + I[:, b]
        n = v.copy()
        for b in order[1:]: n[:, b] = n[:, par[b]] - z[b] * I[:, b]
        d = np.abs(n - v).max(); v = n
        if d < 1e-9: break
    loss = (np.abs(I[:, 1:])**2 * z[1:].real).sum(1); return np.abs(v), loss, s.real.sum(1) + loss
print("own solver against pandapower, largest voltage difference", np.abs(flow(np.zeros((1, 33)))[0][0] - vref).max(), "lowest voltage without charging", vref.min().round(4), "load MW", P0.sum())
rows = []; R = np.random.default_rng(0); T = 8
for c in ("A", "B"):
    ref = g[f"{c}|ref|Usual price"]; ref = ref.reshape(-1, *ref.shape[-2:]) / 3000                      # MW, mean over a three-hour block
    for share in (.2, .4):
        k = share * P0.sum() / ref.sum(1).max(1).mean(); N = ref.shape[1]; places = [R.choice(np.arange(1, 33), N, replace=False) for _ in range(20)]
        for key in [f"{c}|ref|Usual price"] + [f"{c}|{b}|{m}" for b in ("1.2", "0.4", "1.6") if f"{c}|{b}|Fixed" in g for m in ("Fixed", "Proposed")]:
            q = g[key]; q = q.reshape(-1, *q.shape[-2:]) / 3000 * k; agg = q.sum(1); vm, ls, im = [], [], []
            for pl in places:
                p = np.zeros((len(q) * T, 33)); p[:, pl] = q.transpose(0, 2, 1).reshape(-1, N); v, l, i = flow(p); vm.append(v.min(1).reshape(-1, T)); ls.append(l.reshape(-1, T)); im.append(i.reshape(-1, T))
            vm, ls, im = map(np.stack, (vm, ls, im)); _, b, m = key.split("|")
            rows.append(dict(case=c, share=share, beta=b, method=m, energy=agg.sum(1).mean() * 3, peak=agg.max(1).mean(), peak_p95=np.quantile(agg.max(1), .95), top=np.bincount(agg.argmax(1), minlength=T).argmax(), import_peak=im.max(2).mean(), v_day=vm.min(2).mean(), v_worst=vm.min(), below90=100 * (vm < .9).mean(), loss=ls.mean() * 24))
Q = pd.DataFrame(rows); Q.to_csv(OUT / "feeder_check.csv", index=False); pd.set_option("display.width", 200); print(Q.round(4).to_string())
