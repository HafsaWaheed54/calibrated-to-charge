# %% [markdown]
# ## 3. Conformal calibration
# **What is calibrated.** The game moves prices, and prices move demand, so an interval for *observed* demand would not transfer to the equilibrium. We therefore write
# $$D_j(p)=D_j^0\,h_j(p),\qquad h_j(p)=1-\beta\left(\tfrac{p_j}{\bar p_j}-1\right)+\delta\left(\overline{\tfrac{p_{-j}}{\bar p_{-j}}}-1\right),$$
# calibrate only the exogenous base load $D_j^0$ (demand at the reference tariff $\bar p$), and treat $h_j$ as an explicit, literature-based assumption.
#
# **Proposition 1 (price-invariant coverage).** Let $U_j\ge0$, $L_j$ satisfy $P(D_j^0\le U_j,\ PV_j\ge L_j\ \forall j,t)\ge 1-\alpha$. Then for *every* price profile, including one chosen as a function of $(U,L)$ such as an equilibrium $p^\*$,
# $P\big(D_j^0h_j(p^\*)-PV_j\le U_jh_j(p^\*)-L_j\ \forall j,t\big)\ge 1-\alpha$, provided $h_j\ge0$.
# *Proof.* On the event $\{D^0\le U, PV\ge L\}$ multiply the first inequality by $h_j(p^*)\ge0$ and subtract the second; this holds simultaneously for all $p$, so the choice of $p^*$ is irrelevant. ∎
#
# **Corollary (no Bonferroni).** Calibrating one score per day, the *maximum over all players and blocks* of the normalized demand and PV scores, makes the condition above hold jointly at level $1-\alpha$ if calibration and test days are exchangeable. The union bound $1-N\alpha$ is negative for $N=25$, $\alpha=0.1$ and says nothing.
#
# **Proposition 2 (frequency guarantee at the equilibrium).** Let $e_t\in[0,1]$ be the fraction of a player's blocks with unmet demand **at the played equilibrium** on day $t$, and update $a_{t+1}=a_t+\gamma(\bar\alpha-e_t)$. When $a_t\le0$ the correction is the largest score seen, doubled per further step, so the capacity bound is reached after at most $m$ misses. If supply at capacity is always sufficient, then $\tfrac1T\sum_t e_t-\bar\alpha\le\frac{a_1+(m+1)\gamma}{\gamma T}$, for *any* demand sequence and *any* true price response.
# *Proof sketch.* The argument of Gibbs and Candès (2021): $a_t$ cannot fall below $-(m+1)\gamma$, and the updates telescope. It needs only the realized indicator, not the form of $h$. ∎  This is a long-run frequency, **not** a per-hour probability. We claim the upper side only. The constant $m$ is the price of not jumping to full capacity after one miss, which made an earlier version buy far too much on sparse sites.
#
# **Cost-calibrated level.** For a price-taking buyer, one kWh short loses $p+\lambda-c$ and one kWh over loses $c-s$, so the profit-optimal service level is the newsvendor ratio $\tau^\*=\frac{p+\lambda-c}{p+\lambda-s}$. The proposed method (**CG-ACI**) starts from $\tau^\*$ instead of an arbitrary 90 %, corrects it by an offset chosen by playing the game on *calibration* days (competition shifts the best level, because safety stock also moves prices; the safest level within one standard error of the best profit is taken), and feeds the equilibrium shortfall back into the calibration.
#
# | ID | Upper bound $U$ used by the game |
# |---|---|
# | B1 | point forecast (mean) |
# | B1m | point forecast + fixed safety margin (split conformal on residuals) |
# | B2 / B2c | forecast-aided Q-learning, state and orders built on the point forecast / on the conformal bound |
# | B3 | raw quantile regression, uncalibrated |
# | B4 | scenario game: worst of $K=1/\alpha-1$ sampled residual scenarios |
# | B6 | Wasserstein-style robust bound: CVaR of residuals + radius (our re-implementation of the idea in Wen et al., not their code) |
# | P1 | split CQR, Mondrian by player × activity class |
# | P2 | P1 + adaptive conformal inference (ACI) |
# | PJ | day-max joint CQR + online update, simultaneous over all players and blocks |
# | **CG-ACI** | **closed-loop, cost-calibrated ACI (proposed)** |
# | **CG-90** | **the same closed loop at the 90 % level used by P1 and P2**, so that the effect of closing the loop is separated from the choice of level |
# | B5 | oracle, perfect information |

# %%
def q_at(Q, tau):
    """Interpolate predicted quantiles Q (..., NQ) at level tau (broadcast to Q.shape[:-1])."""
    tau = np.broadcast_to(np.clip(tau, TAUS[0], TAUS[-1]), Q.shape[:-1]); i = np.clip(np.searchsorted(TAUS, tau, side="right") - 1, 0, NQ - 2)
    a = np.take_along_axis(Q, i[..., None], -1)[..., 0]; b = np.take_along_axis(Q, i[..., None] + 1, -1)[..., 0]
    w = (tau - TAUS[i]) / (TAUS[i + 1] - TAUS[i]); return a + w * (b - a)

def cq(scores, level):
    """Finite-sample conformal quantile; +inf when the level cannot be reached."""
    s = np.sort(np.ravel(scores)); n = len(s); k = math.ceil((n + 1) * level - 1e-9)
    return np.inf if k > n else (-np.inf if k < 1 else s[k - 1])

def beyond(smax, a, gamma):
    """Correction when the requested level exceeds what n scores can resolve: the largest score seen, doubled for every further ACI step the miss persists.
    It reaches the capacity bound after finitely many misses, without jumping there after a single one."""
    return np.maximum(smax, .05) * 2. ** np.clip(-np.asarray(a) / max(gamma, 1e-9), 0, 30)

def groups_of(ds, fo):
    """Mondrian classes: a block is 'core' if its mean load is at least 20% of the player's peak block (training days only)."""
    m = ds["Y"][fo["train"][0]:fo["train"][-1] + 1][:, ds["players"]].mean(0); return m >= .2 * m.max(1, keepdims=True)

def conformal(sc, st, G, alpha, online, gamma=None, window=None, a0=None):
    """Additive conformal correction per (day, player, block) from calibration scores sc and (for ACI) past test scores st."""
    gamma = CFG["gamma"] if gamma is None else gamma; window = window or CFG["window"]
    Dt, N, _ = st.shape; allS = np.concatenate([sc, st]); nc = len(sc); out = np.zeros_like(st); path = np.full((Dt, N, 2), np.nan)
    for j in range(N):
        for g in (0, 1):
            b = np.where(G[j] == bool(g))[0]
            if not len(b): continue
            if not online: out[:, j, b] = cq(sc[:, j][:, b], 1 - alpha); continue
            a = alpha
            for d in range(Dt):
                path[d, j, g] = a; w = allS[max(0, nc + d - window):nc + d, j][:, b]; Q = cq(w, 1 - max(a, 0)); Q = Q if np.isfinite(Q) else beyond(w.max(), a, gamma)
                out[d, j, b] = Q; a = np.clip(a + gamma * (alpha - (st[d, j, b] > Q).mean()), -20 * gamma, 1 + gamma)
    return (out, path) if online else out

def joint_correction(sc, st, alpha, online, gamma=None):
    """One score per day: the maximum over players and blocks."""
    gamma = gamma or CFG["gamma"]; mc, mt = sc.max((1, 2)), st.max((1, 2)); out = np.zeros(len(mt)); a = alpha
    for d in range(len(mt)):
        if not online: out[d] = cq(mc, 1 - alpha); continue
        h = np.concatenate([mc, mt[:d]])[-CFG["window"]:]; Q = cq(h, 1 - max(a, 0)); out[d] = Q if np.isfinite(Q) else beyond(h.max(), a, gamma); a += gamma * (alpha - float(mt[d] > out[d]))
    return out[:, None, None]

# %% [markdown]
# ## 4. The decentralized game
# Each owner $j$ picks prices $p_{jt}$, grid purchases $g_{jt}\ge0$ and storage schedule $(b^+_{jt},b^-_{jt})$ for the next day:
# $$\max\ \sum_t \big[p_{jt}\hat D_{jt}+s_{jt}(U_{jt}-\hat D_{jt})^+\big]h_{jt}(p)-c_{jt}g_{jt}+s_{jt}\,(\text{planned surplus})_{jt}-\tfrac{\kappa}{2}(\cdot)^2\quad\text{s.t.}\quad g_{jt}+L_{jt}+b^-_{jt}-b^+_{jt}\ \ge\ U_{jt}h_{jt}(p),$$
# where the bracket is expected sales plus the expected resale value of the safety surplus, with state-of-charge dynamics, efficiency $\eta$, power and energy limits, and end-of-day charge restored. The supply constraint is **hard at planning time**; the penalty $\lambda$ applies only to *realized* shortfall at settlement. "V2G" is modelled as aggregate storage because neither dataset records discharging.
#
# **From GNEP to NEP.** Rivals' prices enter $j$'s constraint, so this is a generalized Nash problem. Purchases are otherwise unconstrained above and enter only $j$'s payoff, so the optimal $g$ can be substituted out: cost becomes $c\,y^+-s\,y^-$ with $y=U h(p)-L+b^+-b^-$. The result is an ordinary Nash game on fixed compact convex sets.
#
# **Proposition 3.** (i) *Existence*: with $c\ge s\ge0$ the substituted payoff is continuous in all prices and concave in own actions, so an equilibrium exists (Rosen 1965, Thm 1). (ii) *Uniqueness and convergence without storage*: each block's best response is a clipped scalar whose slope in the rivals' average is at most $\delta/\beta$; for $\delta<\beta$ best response is a sup-norm contraction. With storage the blocks are coupled and we **check** uniqueness (multi-start) and optimality (independent solver) numerically instead of claiming a proof.
# *Proof of (ii).* Where the marginal energy cost $\mu\in\{c,s\}$ is fixed, $x^\*=\tfrac12\big(A/\beta+[\mu U-s(U-\hat D)^+]/\hat D\big)$ with $\partial A/\partial\bar x_{-j}=\delta$, slope $\delta/2\beta$. On the kink $y=0$, $h$ is constant, so $\beta\,dx=\delta\,d\bar x_{-j}$, slope $\delta/\beta$. Clipping to $[x_{\min},x_{\max}]$ is non-expansive. ∎
#
# The equilibrium of all players, days, folds and seeds is computed in one batched ADMM on the GPU.

# %%
F64 = torch.float64
SDEV = DEV
def solve_game(M, U, Lpv, c, s, E, xlo=None, xhi=None, beta=None, delta=None, iters=3000, tol=3e-5, x0=None, rho=0.3, rivals=None, warm=None):
    """Batched equilibrium. M,U,Lpv: (B,N,T) kWh; c,s: (B|1,N,T) cost and salvage relative to the reference price; E: (B,N) battery kWh.
    Prices x are relative to the reference tariff. Returns the plan in kWh."""
    beta = CFG["beta"] if beta is None else beta; delta = CFG["delta"] if delta is None else delta
    t_ = lambda a: torch.as_tensor(np.asarray(a), dtype=F64, device=SDEV)
    M, U, Lpv, E = map(t_, (M, U, Lpv, E)); B, N, _ = M.shape; c, s = t_(c).expand(B, N, T), t_(s).expand(B, N, T)
    S = torch.stack([U.mean(-1), M.mean(-1), Lpv.mean(-1), .1 * E]).amax(0).clamp(min=1e-9)[..., None]; be = t_(beta); be = be.expand(B, N, 1) if be.dim() == 0 else be; m, u, l, e = (M / S).clamp(min=1e-3), U / S, Lpv / S, E[..., None] / S
    lo = t_(CFG["x_min"] if xlo is None else xlo).expand(B, N, T); hi = t_(CFG["x_max"] if xhi is None else xhi).expand(B, N, T)
    eta, kap, pmax = CFG["eta"], CFG["kappa"], e * .75; I = torch.eye(T, dtype=F64, device=SDEV); C = torch.tril(torch.ones(T, T, dtype=F64, device=SDEV))
    kq = kap / e.clamp(min=1e-6)                                     # quadratic wear cost
    # variables v = (x, ch, dis); rows: y, x, ch, dis, soc
    R = torch.zeros(B, N, 5 * T, 3 * T, dtype=F64, device=SDEV); R[..., :T, :T] = -torch.diag_embed(be * u); R[..., :T, T:2*T] = I; R[..., :T, 2*T:] = -I
    for k in range(3): R[..., (k+1)*T:(k+2)*T, k*T:(k+1)*T] = I
    R[..., 4*T:, T:2*T] = eta * C; R[..., 4*T:, 2*T:] = -C / eta
    P = torch.cat([2 * be * m, kq.expand(B, N, 2 * T)], -1)
    # inverted on the CPU: some CUDA builds ship no inverse kernel for older GPUs
    Kinv = torch.linalg.inv((torch.diag_embed(P + 1e-8) + rho * R.transpose(-1, -2) @ R).cpu()).to(SDEV); KR = Kinv @ R.transpose(-1, -2)
    smin, smax = (-.5 * e).expand(B, N, T).clone(), (.5 * e).expand(B, N, T); smin[..., -1] = 0      # SOC relative to a half-full start
    x = torch.full_like(m, 1.) if x0 is None else t_(x0).expand(B, N, T).clone(); zero = torch.zeros_like(m)
    w = torch.cat([zero, x, zero, zero, zero], -1); lam = torch.zeros_like(w); riv = None if rivals is None else t_(rivals)
    if warm is not None: w, lam = warm; x = w[..., T:2*T]
    sv = s * (u - m).clamp(min=0)                                    # expected resale value of the safety surplus, per unit of h
    A_of = lambda x, be=be: 1 + be - delta + delta * (x.sum(1, keepdim=True) - x) / max(N - 1, 1)
    Z = dict(be=be, m=m, u=u, l=l, c=c, s=s, lo=lo, hi=hi, pm=pmax.expand(B, N, T), smin=smin, smax=smax, sv=sv, KR=KR, Ki=Kinv[..., :T], R=R, w=w, lam=lam, x=x, i=torch.arange(B, device=SDEV))
    if riv is not None: Z["riv"] = riv
    fw, fl, fres = w.clone(), lam.clone(), torch.zeros(B, dtype=F64, device=SDEV); it = 0
    for it in range(1, iters + 1):                                   # days that have converged leave the batch
        z = Z; x, w, lam = z["x"], z["w"], z["lam"]; A = A_of(z.get("riv", x), z["be"]); off = z["u"] * A - z["l"]; r = w - lam; r = torch.cat([r[..., :T] - off, r[..., T:]], -1)
        v = rho * (z["KR"] @ r[..., None])[..., 0] - (z["Ki"] @ (z["be"] * z["sv"] - z["m"] * A)[..., None])[..., 0]
        Rv = (z["R"] @ v[..., None])[..., 0]; Rv = torch.cat([Rv[..., :T] + off, Rv[..., T:]], -1); r = Rv + lam
        y = r[..., :T]; ylo, yhi = y - z["s"] / rho, y - z["c"] / rho; y = torch.where(yhi > 0, yhi, torch.where(ylo < 0, ylo, torch.zeros_like(y)))
        wn = torch.cat([y, torch.minimum(torch.maximum(r[..., T:2*T], z["lo"]), z["hi"]), torch.minimum(r[..., 2*T:3*T].clamp(min=0), z["pm"]), torch.minimum(r[..., 3*T:4*T].clamp(min=0), z["pm"]), torch.minimum(torch.maximum(r[..., 4*T:], z["smin"]), z["smax"])], -1)
        z["lam"], z["w"], z["x"] = r - wn, wn, wn[..., T:2*T]
        if it % 25 == 0 or it == iters:
            res = torch.maximum((Rv - wn).abs().amax((1, 2)), (wn - w).abs().amax((1, 2))); done = res < tol; n = int(done.sum()); last = it == iters or n == len(done)
            if last or n > .15 * len(done):
                e_ = torch.ones_like(done) if last else done; i = z["i"][e_]; fw[i], fl[i], fres[i] = z["w"][e_], z["lam"][e_], res[e_]
                if last: break
                Z = {k: a[~done] for k, a in z.items()}
    x, ch, dis = fw[..., T:2*T], fw[..., 2*T:3*T], fw[..., 3*T:4*T]; h = (A_of(x if riv is None else riv) - be * x).clamp(min=0)
    g = (u * h - l + ch - dis).clamp(min=0)                          # exact feasibility of the planning constraint
    o = dict(x=x, h=h, g=g * S, ch=ch * S, dis=dis * S); o = {k: a.cpu().numpy() for k, a in o.items()}; o.update(iters=it, res=fres.cpu().numpy(), state=(fw, fl)); return o

def _probe():
    """Solve a small game on the GPU; fall back to the CPU if this PyTorch build lacks a kernel the solver needs."""
    global SDEV
    r_ = np.random.default_rng(0); M = r_.random((6, 3, T)) + .1; a = (M, 1.3 * M, .1 * M, np.full((1, 3, T), .5), np.full((1, 3, T), .2), np.ones((6, 3)))
    SDEV = "cpu"; ref = solve_game(*a)["x"]
    if DEV == "cuda":
        SDEV = "cuda"
        try: gap = np.abs(solve_game(*a)["x"] - ref).max(); assert gap < 1e-3, f"GPU and CPU prices differ by {gap}"
        except Exception as e: SDEV = "cpu"; print("GPU solver unavailable, using the CPU:", type(e).__name__, str(e)[:120])
    print("game solver runs on:", SDEV)
_probe()

def true_h(x, beta, delta=None):
    d = CFG["delta"] if delta is None else delta; return np.clip(1 - beta * (x - 1) + d * ((x.sum(-2, keepdims=True) - x) / max(x.shape[-2] - 1, 1) - 1), 0, None)

def settle(pl, D0, PV, ds_e, E, beta_true=None):
    """Settle a plan on realized base demand and solar. Money in units of the case currency. beta_true: drivers react differently from the model."""
    pref, c, s, lam = ds_e; D = D0 * (pl["h"] if beta_true is None else true_h(pl["x"], beta_true)); sup = np.maximum(pl["g"] + PV + pl["dis"] - pl["ch"], 0); served = np.minimum(D, sup); un = D - served
    un = np.where(un < 1e-6 * (1 + D), 0, un); wear = .5 * CFG["kappa"] * (pl["ch"] ** 2 + pl["dis"] ** 2) / np.maximum(E[..., None], 1e-6) * pref
    prof = pl["x"] * pref * served - c * pl["g"] + s * (sup - served) - lam * un - wear
    return dict(profit=prof, unmet=un, demand=D, served=served, grid=pl["g"], pay=pl["x"] * pref * served, surplus=sup - served)

# %% [markdown]
# ### 4.1 Forecast-aided Q-learning baseline
# One tabular agent per player learns price and order size from settled profit on the calibration days. State: block × forecast level (3 bins). All agents learn at the same time. The discount factor is 0 because, with storage scheduled by the common optimizer, blocks are not coupled for the agent. It is a faithful stand-in for the idea of forecast-aided Q-learning, not the authors' code.

# %%
QX, QM = np.array([.8, .95, 1.1, 1.25, 1.4]), np.array([.8, 1., 1.25, 1.6, 2.2])
def q_learning(baseC, baseT, D0, PV, PVF, ec, seed, episodes=6000):
    r_ = np.random.default_rng(seed); Dc, N, _ = baseC.shape; pref, c, s, lam = [np.broadcast_to(a, (N, T)) for a in ec]
    edges = np.quantile(baseC, [1/3, 2/3], axis=0); bn = lambda b: (b > edges[0]).astype(int) + (b > edges[1]).astype(int)
    Q = np.zeros((N, T, 3, 25)); cnt = np.zeros_like(Q); J, K = np.meshgrid(range(N), range(T), indexing="ij"); norm = pref * np.maximum(D0.mean((0, 2)), 1e-9)[:, None]
    for ep in range(episodes):
        d = r_.integers(Dc); b = bn(baseC[d]); eps = max(.05, 1 - ep / (.6 * episodes))
        a = np.where(r_.random((N, T)) < eps, r_.integers(25, size=(N, T)), Q[J, K, b].argmax(-1)); x, m = QX[a // 5], QM[a % 5]
        h = np.clip(1 - CFG["beta"] * (x - 1) + CFG["delta"] * ((x.sum(0) - x) / (N - 1) - 1), 0, None)
        g = np.maximum(m * baseC[d] * h - PVF[d], 0); D = D0[d] * h; sup = g + PV[d]; sv = np.minimum(D, sup)
        rew = (x * pref * sv - c * g + s * (sup - sv) - lam * (D - sv)) / norm; cnt[J, K, b, a] += 1; Q[J, K, b, a] += np.maximum(.02, 1 / cnt[J, K, b, a]) * (rew - Q[J, K, b, a])
    b = bn(baseT); a = Q[J[None], K[None], b].argmax(-1); return QX[a // 5], QM[a % 5] * baseT

# %% [markdown]
# ### 4.2 Running every method through the same game

# %%
METHODS = ["B1", "B1m", "B2", "B2c", "B3", "B4", "B6", "P1", "P2", "PJ", "CG-90", "CG-ACI", "B5"]
NAMES = {"B1": "Point forecast", "B1m": "Point + fixed margin", "B2": "Q-learning (point)", "B2c": "Q-learning (conformal)", "B3": "Raw quantiles", "B4": "Scenario-robust", "B6": "Wasserstein-robust",
         "P1": "Split CQR", "P2": "ACI", "PJ": "Joint max-score", "CG-90": "CG-ACI, 90% level", "CG-ACI": "CG-ACI, cost level", "B5": "Oracle"}

class Case:
    """Everything the game needs for one (dataset, fold, seed)."""
    def __init__(s, ds, k, P, pen=None, fam="Ensemble", D0=None):
        fo = ds["folds"][k]; pl = ds["players"]; s.ds, s.fo, s.k = ds, fo, k; s.G = groups_of(ds, fo); s.cap = ds["cap"][pl][:, None]
        lastw = ds["Y"][fo["test"][0] - 28:fo["test"][0]][:, pl].sum(-1).mean(0)                # assets sized on the last 28 pre-test days
        kwp = CFG["pv_share"] * lastw / ds["pv"][fo["train"]].sum(-1).mean(); s.kwp = kwp; s.E = CFG["batt_share"] * lastw
        c = ds["c"][pl]; pref = ds["pref"][pl]; pen = CFG["pen"] if pen is None else pen
        s.ec = (pref, c, CFG["salvage"] * c, pen * pref); s.tau = (pref + s.ec[3] - c) / (pref + s.ec[3] - s.ec[2]); s.norm = (pref.mean(1) * lastw)
        for part in ("cal", "test"):
            q = P[part][fam].astype(float); i = fo[part]; pv = ds["pv"][i][:, None] * kwp[None, :, None]; pvf = ds["pvf"][i][:, None] * kwp[None, :, None]
            y = P[part]["y"].astype(float) if (D0 is None or part == "cal") else D0
            setattr(s, part, dict(q=q[..., :NQ], m=q[..., NQ], sc=P[part]["scale"][..., None].astype(float), y=y, pv=pv, pvf=pvf, net=y + pvf - pv))   # net: demand-equivalent of the net load
    def clip(s, U): return np.clip(np.nan_to_num(U, posinf=1e18, neginf=-1e18), 0, s.cap)
    def spread(s):
        """Normalizer of the joint score: predicted spread plus the player's day-to-day variability in training, so that nearly idle sites cannot dominate the maximum."""
        sd = s.ds["Y"][s.fo["train"]][:, s.ds["players"]].std((0, 2))[None, :, None]; return [p["q"][..., -1] - p["q"][..., 4] + sd for p in (s.cal, s.test)]
    def scores(s, level):
        return [(p["net"] - q_at(p["q"], level)) / p["sc"] for p in (s.cal, s.test)]

def bounds(C, seed=0, alpha=None, which=None, gamma=None, mondrian=True):
    """Upper bounds U (days, players, blocks) for every open-loop method."""
    a = CFG["alpha"] if alpha is None else alpha; c, t = C.cal, C.test; out = {}; r = np.random.default_rng(seed); N = c["y"].shape[1]; G = C.G if mondrian else np.ones_like(C.G)
    want = lambda k: which is None or k in which; res = (c["net"] - c["m"]) / c["sc"]
    if want("B1"): out["B1"] = t["m"]
    if want("B1m"): out["B1m"] = t["m"] + np.array([cq((c["net"] - c["m"])[:, j], 1 - a) for j in range(N)])[None, :, None]
    if want("B3"): out["B3"] = q_at(t["q"], 1 - a)
    if want("B4"):
        K = max(1, round(1 / a - 1)); d = r.integers(len(res), size=(K,) + t["m"].shape); jj, kk = np.arange(N)[None, None, :, None], np.arange(T)[None, None, None]
        out["B4"] = t["m"] + t["sc"] * res[d, jj, kk].max(0)
    if want("B6"):
        def cv(z, tau): z = np.sort(z.ravel()); return z[min(int(tau * len(z)), len(z) - 1):].mean()
        U6 = np.zeros_like(t["m"]); h_ = len(res) // 2; tb = C.tau.mean(1); co = np.stack([C.ec[0] + C.ec[3] - C.ec[1], C.ec[1] - C.ec[2]])
        for j in range(N):
            for g in (False, True):
                b = np.where(G[j] == g)[0]
                if not len(b): continue
                best = (np.inf, 0)
                for e in (0, .005, .01, .02, .04, .08):                                      # radius tuned on held-out calibration days
                    z = res[h_:, j][:, b] - (cv(res[:h_, j][:, b], tb[j]) + e / (1 - tb[j])); w = c["sc"][h_:, j]; best = min(best, ((np.where(z > 0, co[0, j, b] * z, -co[1, j, b] * z) * w).mean(), e))
                U6[:, j, b] = (t["m"][:, j] + t["sc"][:, j] * (cv(res[:, j][:, b], tb[j]) + best[1] / (1 - tb[j])))[:, b]
        out["B6"] = U6
    if want("P1") or want("P2"):
        sc, st = C.scores(1 - a); base = q_at(t["q"], 1 - a)
        if want("P1"): out["P1"] = base + t["sc"] * conformal(sc, st, G, a, False)
        if want("P2"): o, C.path = conformal(sc, st, G, a, True, gamma); out["P2"] = base + t["sc"] * o
    if want("PJ"):
        lv = .95; sp = C.spread(); sD = [(p["y"] - q_at(p["q"], lv)) / w for p, w in zip((c, t), sp)]; pk = np.maximum(C.ds["pvf"].max() * C.kwp, 1e-9)[None, :, None]
        sP = [np.where(p["pvf"] > 1e-6 * pk, (p["pvf"] - p["pv"]) / pk, -9.) for p in (c, t)]
        k = joint_correction(np.maximum(sD[0], sP[0]), np.maximum(sD[1], sP[1]), a, True, gamma); out["PJ"] = q_at(t["q"], lv) + sp[1] * k; out["_PJ_L"] = np.maximum(np.where(np.isfinite(k), t["pvf"] - pk * np.where(np.isfinite(k), k, 0), 0), 0)
    return {k: (v if k[0] == "_" else C.clip(v)) for k, v in out.items()}

def play_many(jobs, beta_true=None, chunk=40000, **kw):
    """Solve many (case, bounds) jobs of one dataset in a few large batches, then settle each. A job is a dict: C, U, and optional L, M, x."""
    out = []; n0 = jobs[0]["U"].shape[1]; sizes = [len(j["U"]) for j in jobs]; k = 0
    while k < len(jobs):
        e, tot = k, 0
        while e < len(jobs) and (tot == 0 or (tot + sizes[e]) * n0 <= chunk): tot += sizes[e]; e += 1
        J = jobs[k:e]; cat = lambda f: np.concatenate([f(j) for j in J]); full = lambda a, j: np.broadcast_to(a, j["U"].shape)
        pl = solve_game(cat(lambda j: j["M"] if j.get("M") is not None else j["C"].test["m"]), cat(lambda j: j["U"]), cat(lambda j: j["L"] if j.get("L") is not None else j["C"].test["pvf"]),
                        cat(lambda j: full(j["C"].ec[1] / j["C"].ec[0], j)), cat(lambda j: full(j["C"].ec[2] / j["C"].ec[0], j)), cat(lambda j: np.broadcast_to(j["C"].E, j["U"].shape[:2])),
                        xlo=cat(lambda j: full(CFG["x_min"] if j.get("x") is None else j["x"], j)), xhi=cat(lambda j: full(CFG["x_max"] if j.get("x") is None else j["x"], j)), **kw)
        p = 0
        for j in J:
            n = len(j["U"]); q = {a: pl[a][p:p + n] for a in ("x", "h", "g", "ch", "dis")}; C = j["C"]; rs_ = pl["res"][p:p + n]; p += n
            r = settle(q, C.test["y"], C.test["pv"], C.ec, C.E, beta_true); r.update(plan=q, U=j["U"], iters=pl["iters"], res=rs_); out.append(r)
        k = e
    return out
def play(C, U, L=None, M=None, x=None, **kw): return play_many([dict(C=C, U=U, L=L, M=M, x=x)], **kw)[0]

def closed_loop(cases, gamma=None, window=None, tau=None, adapt=True, feedback=True, beta_true=None, **kw):
    """CG-ACI. All (fold, seed) cases of a dataset advance together, one day at a time; each day needs one batched equilibrium solve.
    tau=None uses the calibrated service level C.level; feedback=False uses the forecast error at the reference tariff instead of the equilibrium shortfall."""
    gamma = CFG["gamma"] if gamma is None else gamma; window = window or CFG["window"]; R, N = len(cases), cases[0].cal["y"].shape[1]; Dt = min(len(C.test["y"]) for C in cases)
    lev = [np.broadcast_to(C.level if tau is None else tau, (N, T)) for C in cases]; S = [C.scores(l) for C, l in zip(cases, lev)]; S = [(np.concatenate(z), len(z[0])) for z in S]
    st_ = None; adj = np.zeros((R, N, 2)); Us, rs = np.zeros((R, Dt, N, T)), []; path = np.zeros((R, Dt, N, 2)); c_, s_ = [np.stack([C.ec[i] / C.ec[0] for C in cases]) for i in (1, 2)]; E = np.stack([C.E for C in cases])
    base = [q_at(C.test["q"], l) for C, l in zip(cases, lev)]
    for d in range(Dt):
        for r, C in enumerate(cases):
            A, nc = S[r]; w = A[max(0, nc + d - window):nc + d]
            for j in range(N):
                for g in (0, 1):
                    b = np.where(C.G[j] == bool(g))[0]
                    if not len(b): continue
                    z = np.sort(w[:, j][:, b].ravel()); n = len(z); k = np.ceil((n + 1) * (lev[r][j, b] + adj[r, j, g]) - 1e-9).astype(int)
                    Us[r, d, j, b] = base[r][d, j, b] + C.test["sc"][d, j, 0] * np.where(k > n, beyond(z[-1], 1 - lev[r][j, b] - adj[r, j, g], gamma), z[np.clip(k - 1, 0, n - 1)])
            Us[r, d] = C.clip(Us[r, d])
        path[:, d] = adj; f = lambda key: np.stack([C.test[key][d] for C in cases]); pl = solve_game(f("m"), Us[:, d], f("pvf"), c_, s_, E, iters=800, tol=1e-4, warm=st_, **kw); st_ = pl["state"]
        ec = [np.stack([C.ec[i] for C in cases]) for i in range(4)]; o = settle(pl, f("y"), f("pv"), ec, E, beta_true)
        if beta_true is not None:                                    # the owner sees demand and backs out the base load with the assumed response
            for r, C in enumerate(cases): S[r][0][S[r][1] + d] = (o["demand"][r] / np.maximum(pl["h"][r], .05) + f("pvf")[r] - f("pv")[r] - base[r][d]) / C.test["sc"][d]
        o["plan"] = {k: pl[k] for k in ("x", "h", "g", "ch", "dis")}; rs.append(o)
        if adapt:
            miss = (o["unmet"] > 0) if feedback else (f("net") > Us[:, d])
            for r, C in enumerate(cases):
                for g in (0, 1):
                    mk = C.G == bool(g); n = mk.sum(1); tgt = ((1 - lev[r]) * mk).sum(1) / np.maximum(n, 1); err = (miss[r] * mk).sum(1) / np.maximum(n, 1)
                    adj[r, :, g] = np.where(n > 0, np.clip(adj[r, :, g] - gamma * (tgt - err), -1, tgt + 20 * gamma), 0)
    out = []
    for r in range(R):
        o = {k: np.stack([x[k][r] for x in rs]) for k in rs[0] if k != "plan"}; o["plan"] = {k: np.stack([x["plan"][k][r] for x in rs]) for k in ("x", "h", "g", "ch", "dis")}; o["U"], o["adj"] = Us[r], path[r]; out.append(o)
    return out

def choose_level(cases, offsets=(-.05, 0, .05, .10, .15)):
    """Pick one offset to the newsvendor level per case by playing the game on the second half of the CALIBRATION days (scores from the first half).
    Profit is flat near its optimum, so the highest level within one standard error of the best is used."""
    jobs, tag = [], []
    for i, C in enumerate(cases):
        h_ = len(C.cal["y"]) // 2; V = object.__new__(Case); V.__dict__.update(C.__dict__); V.test = {k: a[h_:] for k, a in C.cal.items()}
        for o in offsets:
            lv = np.clip(C.tau + o, .5, .97); s_ = ((C.cal["net"] - q_at(C.cal["q"], lv)) / C.cal["sc"])[:h_]; U = np.zeros_like(V.test["m"]); b_ = q_at(V.test["q"], lv)
            for j in range(U.shape[1]):
                for g in (False, True):
                    b = np.where(C.G[j] == g)[0]
                    for t_ in b: U[:, j, t_] = b_[:, j, t_] + V.test["sc"][:, j, 0] * cq(s_[:, j][:, b], min(lv[j, t_], .97))
            jobs.append(dict(C=V, U=C.clip(np.where(np.isfinite(U), U, C.cap[None])))); tag.append((i, o))
    val = {}
    for (i, o), r in zip(tag, play_many(jobs)): val[i, o] = r["profit"].sum(-1).mean(1) / cases[i].norm.mean()          # daily fleet profit
    for i, C in enumerate(cases):
        best = max(offsets, key=lambda o: val[i, o].mean()); ok = []
        for o in offsets:                                                                     # one-standard-error rule: the safest level that is not clearly worse
            z = val[i, best] - val[i, o]; ok.append(o if o >= best and z.mean() <= z.std(ddof=1) / math.sqrt(len(z)) else best)
        C.offset = max(ok); C.level = np.clip(C.tau + C.offset, .5, .97)

def job_list(C, seed, which=None, alpha=None, gamma=None, mondrian=True):
    """Open-loop jobs for one case."""
    a = CFG["alpha"] if alpha is None else alpha; w = METHODS if which is None else which; B = bounds(C, seed, a, set(w) | ({"P1"} if "B2c" in w else set()), gamma, mondrian); t, c = C.test, C.cal; J = {}
    for k in w:
        if k in B: J[k] = dict(C=C, U=B[k], L=B.get("_PJ_L") if k == "PJ" else None)
    for k in ("B2", "B2c"):
        if k not in w: continue
        if k == "B2": bc, bt = c["m"], t["m"]
        else:
            sc_ = C.scores(1 - a)[0]; bc, bt = C.clip(q_at(c["q"], 1 - a) + c["sc"] * conformal(sc_, sc_, C.G, a, False)), B["P1"]
        x, U = q_learning(bc, bt, c["y"], c["pv"], c["pvf"], C.ec, seed); J[k] = dict(C=C, U=C.clip(U), x=x)
    if "B5" in w: J["B5"] = dict(C=C, U=t["y"], L=t["pv"], M=t["y"])
    return J

def run_all(cases, seeds, which=None, alpha=None, gamma=None, mondrian=True, beta_true=None, cl=None, **kw):
    """Open-loop methods in one batch plus the closed loop. Returns one dict of results per case."""
    w = METHODS if which is None else which; Js = [job_list(C, s, [m for m in w if m not in ("CG-ACI", "CG-90")], alpha, gamma, mondrian) for C, s in zip(cases, seeds)]
    flat = [(i, k, j) for i, J in enumerate(Js) for k, j in J.items()]; out = [{} for _ in cases]
    if flat:
        for (i, k, _), r in zip(flat, play_many([j for *_, j in flat], beta_true, **kw)): out[i][k] = r
    if "CG-ACI" in w:
        for i, r in enumerate(closed_loop(cases, beta_true=beta_true, **(cl or {}), **kw)): out[i]["CG-ACI"] = r
    if "CG-90" in w:
        for i, r in enumerate(closed_loop(cases, beta_true=beta_true, tau=np.full_like(cases[0].tau, 1 - CFG["alpha"]), **kw)): out[i]["CG-90"] = r
    return out
