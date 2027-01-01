# %% [markdown]
# ## 5. Learning the price response, then calibrating what was learned
# **Why this section replaces the earlier stress test.** In the first version, plain ACI was handed the *true* base demand when drivers reacted differently from the assumption. No owner can observe that. Here every method sees only its own sales, posted prices and earlier forecasts. The old variant is kept as one line so that the difference is visible.
#
# **Noise-weighted learning (NW).** Owner $j$ knows $D_{jt}=D^0_{jt}\,h_j(p;\beta)$ and a forecast $m_{jt}$ of $D^0_{jt}$. With $z=-m(x_j-1)$ and $y=D-m\,(1+\delta(\bar x_{-j}-1))$, sales follow $y=\beta z+e$. The noise variance $\sigma^2_t$ and its within-day dependence (design effect $\kappa$) come from the **calibration** residuals, and the prior $\beta\sim N(\beta_0,\tau^2)$ from the published range of own-price elasticities. The posterior mean
# $$\hat\beta=\frac{\kappa^{-1}\sum zy/\sigma^2+\beta_0/\tau^2}{\kappa^{-1}\sum z^2/\sigma^2+1/\tau^2}$$
# learns fast where sales are informative and stays near the assumption where they are not. ACI then runs on the base load *implied* by $\hat\beta$, so its feedback covers what is left of the learning error.
#
# **How the rule was chosen.** Significance gates, shrinkage gates and a one-day-ahead test were compared with NW on the second half of the *calibration* days with one seed, and were worse. The question itself was prompted by an earlier look at the test days, so this run is a confirmation on more seeds, not a fresh hold-out. $\tau=0.4$ was fixed before the run; 0.2 and 0.8 are reported as sensitivity.

# %%
def learn_loop(cases, resp, est=None, tau_b=.4, raw=False, true_base=False, shortfall=False, known=None, level=.9):
    """One day at a time, all (fold, seed) cases together. resp(d, x, rivals) is the true response, unknown to owners.
    est: None (keep the assumed response) | 'ols' (weak fixed prior) | 'nw' (noise-weighted)."""
    gamma, window, de, b0 = CFG["gamma"], CFG["window"], CFG["delta"], CFG["beta"]; R, N = len(cases), cases[0].cal["y"].shape[1]; Dt = min(len(C.test["y"]) for C in cases); al = 1 - level
    S = [C.scores(level) for C in cases]; S = [(np.concatenate(z), len(z[0])) for z in S]; base = [q_at(C.test["q"], level) for C in cases]; adj = np.zeros((R, N, 2)); rs, Bh, H = [], [], []
    c_, s_ = [np.stack([C.ec[i] / C.ec[0] for C in cases]) for i in (1, 2)]; E = np.stack([C.E for C in cases]); ec = [np.stack([C.ec[i] for C in cases]) for i in range(4)]
    f = lambda key, d: np.stack([C.test[key][d] for C in cases]); st_ = None; bh = np.full((R, N), b0 if known is None else known)
    e0 = [C.cal["y"] - C.cal["m"] for C in cases]; V0 = np.stack([(e**2).mean(0) + .05 * (e**2).mean((0, 2))[:, None] + 1e-9 for e in e0]); DE = np.stack([np.maximum((e.sum(-1)**2).mean(0) / ((e**2).mean(0).sum(-1) + 1e-9), 1) for e in e0])
    weak = 7 * T * .01 * np.stack([(C.cal["m"]**2).mean((0, 2)) for C in cases]); zy, zz, wy, wz = [np.zeros((R, N)) for _ in range(4)]
    for d in range(Dt):
        U = np.zeros((R, N, T))
        for r, C in enumerate(cases):
            A, nc = S[r]; w = A[max(0, nc + d - window):nc + d]
            for j in range(N):
                for g in (0, 1):
                    b = np.where(C.G[j] == bool(g))[0]
                    if not len(b): continue
                    if raw: U[r, j, b] = base[r][d, j, b]; continue
                    z = np.sort(w[:, j][:, b].ravel()); n = len(z); lv = level + adj[r, j, g]; k = math.ceil((n + 1) * lv - 1e-9)
                    U[r, j, b] = base[r][d, j, b] + C.test["sc"][d, j, 0] * (beyond(z[-1], 1 - lv, gamma) if k > n else z[min(max(k - 1, 0), n - 1)])
            U[r] = C.clip(U[r])
        m, pv, pvf = f("m", d), f("pv", d), f("pvf", d); pl = solve_game(m, U, pvf, c_, s_, E, iters=1500, tol=1e-4, beta=bh[..., None], warm=st_); st_ = pl["state"]; x = pl["x"]; rv = (x.sum(1, keepdims=True) - x) / (N - 1)
        o = settle({**pl, "h": resp(d, x, rv)}, f("y", d), pv, ec, E); rs.append(dict(profit=o["profit"], unmet=o["unmet"], demand=o["demand"])); Bh.append(bh.copy())
        net = f("net", d) if true_base else o["demand"] / np.maximum(1 - bh[..., None] * (x - 1) + de * (rv - 1), .05) + pvf - pv
        miss = o["unmet"] > 0 if shortfall else net > U + 1e-9
        for r, C in enumerate(cases):
            S[r][0][S[r][1] + d] = (net[r] - base[r][d]) / C.test["sc"][d]
            for g in (0, 1):
                mk = C.G == bool(g); n = mk.sum(1); err = (miss[r] * mk).sum(1) / np.maximum(n, 1); adj[r, :, g] = np.where(n > 0, np.clip(adj[r, :, g] - gamma * (al - err), -1, al + 20 * gamma), 0)
        z, y = -m * (x - 1), o["demand"] - m * (1 + de * (rv - 1)); zy += (z * y).sum(-1); zz += (z * z).sum(-1); wy += (z * y / V0).sum(-1) / DE; wz += (z * z / V0).sum(-1) / DE
        if est == "ols": bh = np.clip((zy + weak * b0) / (zz + weak), de + .05, 2.5)
        if est == "nw": bh = np.clip((wy + b0 / tau_b**2) / (wz + 1 / tau_b**2), de + .05, 2.5)
    return [{**{k: np.stack([q[k][r] for q in rs]) for k in rs[0]}, "bh": np.stack([q[r] for q in Bh])} for r in range(R)]

def responses(N):
    de = CFG["delta"]; lin = lambda b: (lambda d, x, rv: np.clip(1 - b * (x - 1) + de * (rv - 1), 0, None))
    het = np.random.default_rng(0).uniform(.4, 1.6, N)[None, :, None]; tod = np.where((np.arange(T) >= 2) & (np.arange(T) < 7), .5, 1.5)[None, None]
    return {"As assumed (1.2)": lin(1.2), "Weak (0.4)": lin(.4), "Weaker (0.8)": lin(.8), "Stronger (1.6)": lin(1.6), "Differs by owner": lin(het), "Differs by hour": lin(tod), "Switches 1.6 to 0.4": lambda d, x, rv: lin(1.6 if d < 14 else .4)(d, x, rv), "Constant elasticity": lambda d, x, rv: x**-.8 * rv**de}
KNOWN = {"As assumed (1.2)": 1.2, "Weak (0.4)": .4, "Weaker (0.8)": .8, "Stronger (1.6)": 1.6}
LM = {"ACI, true base load (first version)": dict(true_base=True), "ACI, assumed response": dict(), "CG-ACI, 90% level": dict(shortfall=True), "ACI + plain learning": dict(est="ols"), "Quantile + NW learning": dict(est="nw", raw=True), "ACI + NW learning (proposed)": dict(est="nw")}
PROP, BASE_, PLAIN = "ACI + NW learning (proposed)", "ACI, assumed response", "ACI + plain learning"
KEYS = {c: [(k, s_) for k in range(len(DS[c]["folds"])) for s_ in range(CFG["seeds"])] for c in DS}
rows, DAYS = [], {}
def keep(c, cs, sn, nm, res):
    for (k, s_), C, r in zip(KEYS[c], cs, res):
        rows.append(dict(case=c, fold=k, seed=s_, response=sn, method=nm, profit=100 * (r["profit"].sum(-1) / C.norm).mean(), unmet=100 * r["unmet"].sum() / r["demand"].sum(), learned=np.median(r["bh"][-1])))
        DAYS.setdefault((c, sn, nm), {}).setdefault(k, []).append(100 * (r["profit"].sum(-1) / C.norm).mean(-1))
for c in DS:
    cs = [Case(DS[c], k, PRED[c, k, s_]) for k, s_ in KEYS[c]]
    for sn, h in responses(len(cs[0].E)).items():
        for nm, kw in LM.items(): keep(c, cs, sn, nm, learn_loop(cs, h, **kw))
        if sn in KNOWN: keep(c, cs, sn, "ACI, response known", learn_loop(cs, h, known=KNOWN[sn]))
        if sn in ("As assumed (1.2)", "Weak (0.4)", "Stronger (1.6)"):
            for t_ in (.2, .8): keep(c, cs, sn, f"Proposed, tau {t_}", learn_loop(cs, h, est="nw", tau_b=t_))
        pd.DataFrame(rows).to_csv(f"{TAB}/response_learning.csv", index=False); log(DS[c]["title"], "|", sn, "done")
LR = pd.DataFrame(rows)
for v in ("profit", "unmet", "learned"): print(v); display(LR.pivot_table(index=["case", "response"], columns="method", values=v, sort=False).round(2))

# %% [markdown]
# ### 5.1 Paired comparison
# Seeds are averaged first. Intervals resample whole weeks of test days. Folds won is the honest replication count, because seeds share test days.

# %%
def week_ci(x, n=2000, block=7, seed=0):
    r = np.random.default_rng(seed); nb = math.ceil(len(x) / block); i = (r.integers(0, len(x) - block + 1, size=(n, nb))[..., None] + np.arange(block)).reshape(n, -1)[:, :len(x)]; return np.percentile(x[i].mean(1), [2.5, 97.5])
series = lambda c, sn, nm: np.concatenate([np.mean(DAYS[c, sn, nm][k], 0) for k in sorted(DAYS[c, sn, nm])]); q = []
FD = LR.groupby(["case", "response", "method", "fold"], sort=False)[["profit", "unmet"]].mean()
for c in DS:
    for sn in LR.response.unique():
        for ref, a in ((BASE_, PROP), (PLAIN, PROP), ("Quantile + NW learning", PROP), (BASE_, "CG-ACI, 90% level"), (BASE_, PLAIN)):
            d = series(c, sn, a) - series(c, sn, ref); lo, hi = week_ci(d); g = FD.loc[(c, sn, a)] - FD.loc[(c, sn, ref)]
            q.append(dict(case=c, response=sn, method=a, reference=ref, profit_diff=d.mean(), ci_lo=lo, ci_hi=hi, profit_folds_won=f"{(g.profit > 0).sum()}/{len(g)}", unmet_diff=g.unmet.mean(), unmet_folds_won=f"{(g.unmet < 0).sum()}/{len(g)}"))
PC = pd.DataFrame(q); PC.to_csv(f"{TAB}/response_paired.csv", index=False)
with pd.option_context("display.max_rows", None): display(PC.round(2))

# %%
mpl.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "Liberation Sans", "DejaVu Sans"], "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8, "axes.titlelocation": "left", "legend.fontsize": 7.2, "xtick.labelsize": 7.2, "ytick.labelsize": 7.2,
    "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": .7, "xtick.major.width": .7, "ytick.major.width": .7, "xtick.major.size": 3, "ytick.major.size": 3, "legend.frameon": False, "lines.linewidth": 1.4, "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.bbox": "tight", "savefig.pad_inches": .03, "figure.dpi": 130, "mathtext.fontset": "dejavusans"})
RN = list(LR.response.unique()); fig, ax = plt.subplots(2, 2, figsize=(7.2, 5.2), sharey=True); yy = np.arange(len(RN))[::-1]; ST_ = ((PLAIN, "#7A7A7A", "o", .17), (PROP, "#C8315B", "D", -.17))
for i, c in enumerate(DS):
    for nm, col, mk, dy in ST_:
        t = PC[(PC.case == c) & (PC.method == nm) & (PC.reference == BASE_)].set_index("response").loc[RN]
        ax[i, 0].errorbar(t.profit_diff, yy + dy, xerr=[t.profit_diff - t.ci_lo, t.ci_hi - t.profit_diff], fmt=mk, color=col, ms=4, lw=1, label=nm); ax[i, 1].plot(t.unmet_diff, yy + dy, mk, color=col, ms=4)
    for j, xl in enumerate(("Profit change (points of revenue)", "Change in unmet demand (points)")):
        a = ax[i, j]; a.axvline(0, color="k", lw=.7); a.set_yticks(yy, RN); a.set_xlabel(xl); a.set_title({"A": "Workplace", "B": "UrbanEV"}[c]); a.text(-.02, 1.04, "abcd"[2 * i + j], transform=a.transAxes, fontsize=10, fontweight="bold", ha="right"); a.grid(axis="x", lw=.4, color="#DDDDDD"); a.set_axisbelow(True)
h_, l_ = ax[0, 0].get_legend_handles_labels(); fig.tight_layout(rect=(0, .05, 1, 1)); fig.legend(h_, l_, loc="lower center", ncol=2)
for e in ("pdf", "png"): fig.savefig(f"{FIG}/fig11_response_learning.{e}", dpi=600 if FULL else 200)
plt.show(); plt.close(fig)
open(f"{FIG}/fig11_caption.md", "w").write(f"Learning the price response from sales, against ACI that keeps the assumed response, for eight kinds of true driver behaviour. (a, c) Profit change with 95% intervals from a 7-day block bootstrap of seed-averaged test days. (b, d) Change in unmet demand, mean over folds; negative is better. {CFG['seeds']} seeds.")
json.dump(dict(config=CFG, mode=RUN_MODE, provenance=PROV, device=DEV, minutes=(time.time() - T0) / 60), open(f"{OUT}/run_info.json", "w"), indent=1, default=str)
with zipfile.ZipFile(f"{OUT}/response_learning_results.zip", "w", zipfile.ZIP_DEFLATED) as zf:
    for p in glob.glob(f"{FIG}/*") + glob.glob(f"{TAB}/*") + [f"{OUT}/run_info.json"]: zf.write(p, os.path.relpath(p, OUT))
log("finished. Download response_learning_results.zip from the Output tab.")
