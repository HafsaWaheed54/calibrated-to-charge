# %% [markdown]
# # Calibrated to Charge: learning the price response
# *Companion run to the main notebook. It retrains the same forecasters and tests price-response learning with every method limited to what an owner can observe.*
# ### Conformal prediction–guided game-theoretic scheduling for risk-aware decentralized EV charging
#
# **How to run on Kaggle:** *Settings → Accelerator → GPU T4 x2*, *Settings → Internet → On*, then **Run All**. Nothing else is required: the notebook finds or downloads its data.
# Optional: *Add Input →* `michaelbryantds/electric-vehicle-charging-dataset` to attach the workplace data instead of downloading it.
#
# | | Case A – Workplace (US Midwest) | Case B – UrbanEV (Shenzhen) |
# |---|---|---|
# | Source | Asensio et al., *Sci Data* 8, 168 (2021), doi:10.7910/DVN/QF1PMO | Li et al., *Sci Data* 12, 523 (2025), doi:10.5061/dryad.np5hqc04z |
# | Demand | **real**, 3,395 sessions, sparse, growing fast | **real**, 275 zones, hourly, dense |
# | Tariff | simulated | **real** energy price and service fee |
# | PV | irradiance at an *assumed* location | irradiance at the true city |
# | Storage, price response, competition between owners | simulated | simulated |
#
# **Pipeline:** forecast → conformal calibration → decentralized pricing/procurement game → settlement on real demand → feedback to calibration. Corruption and attack tests form an evaluation harness *around* this loop.
#
# Every table, verdict and figure below is computed from the run. No result is typed in by hand, including the verdicts on the hypotheses.

# %% [markdown]
# ## 0. Configuration

# %%
import os, sys, glob, json, math, time, warnings, subprocess, zipfile, urllib.request, urllib.parse
warnings.filterwarnings("ignore")
def _need(mod, pip=None):
    try: __import__(mod)
    except ImportError: subprocess.run([sys.executable, "-m", "pip", "install", "-q", pip or mod], check=True)
for m in ["lightgbm", "torch", "scipy", "pandas", "matplotlib"]: _need(m)
import numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as F
import lightgbm as lgb, matplotlib as mpl, matplotlib.pyplot as plt
from scipy import stats
from scipy.optimize import minimize
try:
    from IPython.display import display
except ImportError: display = print

RUN_MODE = os.environ.get("C2C_MODE", "full")      # "full" for the paper, "quick" for a smoke test
FULL = RUN_MODE == "full"
CFG = dict(
    seeds        = 10 if FULL else 1,              # independent training seeds
    stress_seeds = 10 if FULL else 1,
    abl_seeds    = 3 if FULL else 1,               # seeds for the sensitivity and ablation study
    pgd_steps    = 20 if FULL else 4,              # attack strength
    epochs       = 60 if FULL else 14,
    gbm_trees    = 300 if FULL else 120,
    train_zones  = 200 if FULL else 40,            # UrbanEV zones used to train the global model
    players_B    = 25,                             # UrbanEV zones that play the game
    T = 8, L = 21,                                 # 3-hour blocks per day; days of history seen by a model
    alpha = 0.10, gamma = 0.03, window = 60,       # miscoverage target, ACI step, ACI score window (days)
    beta = 1.2, delta = 0.4,                       # own- and cross-price response (dimensionless, assumed)
    pen = 1.0, salvage = 0.35,                     # unserved-energy penalty (x reference price), salvage (x energy cost)
    pv_share = 0.30, batt_share = 0.20,            # PV energy and battery size as a share of mean daily demand
    tz_A = "America/Chicago",                       # clock assumption for the workplace data (Section 1.2)
    x_min = 0.6, x_max = 1.5, eta = 0.95, kappa = 0.05)
OUT = "/kaggle/working" if os.path.isdir("/kaggle/working") else os.path.abspath("outputs")
FIG, TAB, RAW = [os.path.join(OUT, d) for d in ("figures", "tables", "data_cache")]
for d in (FIG, TAB, RAW): os.makedirs(d, exist_ok=True)
DEV = "cuda" if torch.cuda.is_available() else "cpu"
if DEV == "cuda": torch.backends.cudnn.benchmark = True
pd.set_option("display.width", 200); pd.set_option("display.max_columns", 40)
T, L = CFG["T"], CFG["L"]
TAUS = np.array([.025, .05, .10, .25, .50, .70, .80, .85, .90, .95, .975]); NQ = len(TAUS)
def seed_all(s): np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)
T0 = time.time()
def log(*a): print(f"[{(time.time()-T0)/60:6.1f} min]", *a, flush=True)
log("mode:", RUN_MODE, "| device:", torch.cuda.get_device_name(0) if DEV == "cuda" else "cpu", "| torch", torch.__version__)
if FULL and DEV == "cpu": print("WARNING: no GPU found. Turn on the accelerator, or set RUN_MODE='quick'.")

# %% [markdown]
# ## 1. Data
# ### 1.1 Loading
# Each source is tried in order: attached Kaggle input, `kagglehub`, then a public mirror. The source actually used is printed and saved with the results.

# %%
PROV = {}
def fetch(url, path, tries=3):
    if os.path.exists(path) and os.path.getsize(path) > 0: return path
    for k in range(tries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=120) as r, open(path + ".part", "wb") as f: f.write(r.read())
            os.replace(path + ".part", path); return path
        except Exception as e:
            err = e; time.sleep(2 * (k + 1))
    raise RuntimeError(f"Could not download {url}: {err}. Turn on Settings > Internet, or attach the dataset.")

def find_csv(root, needed):
    for p in glob.glob(os.path.join(root, "**", "*.csv"), recursive=True):
        try: cols = {c.lower().replace("_", "") for c in pd.read_csv(p, nrows=0).columns}
        except Exception: continue
        if needed <= cols: return p

def load_workplace():
    need = {"kwhtotal", "created", "ended", "stationid", "locationid"}
    p = find_csv("/kaggle/input", need)
    if p: PROV["workplace"] = "Kaggle input: " + p
    else:
        try:
            _need("kagglehub"); import kagglehub
            p = find_csv(kagglehub.dataset_download("michaelbryantds/electric-vehicle-charging-dataset"), need)
            if p: PROV["workplace"] = "kagglehub michaelbryantds/electric-vehicle-charging-dataset"
        except Exception as e: print("kagglehub unavailable:", type(e).__name__)
    if p: df = pd.read_csv(p)
    else:                                            # same 3,395 sessions, redistributed in the R package fosdata, with dates kept as text
        _need("pyreadr"); import pyreadr
        f = fetch("https://raw.githubusercontent.com/speegled/fosdata/master/data/ecars.rda", f"{RAW}/ecars.rda")
        df = list(pyreadr.read_r(f).values())[0]; PROV["workplace"] = "GitHub speegled/fosdata::ecars"
    df.columns = [c.lower().replace("_", "") for c in df.columns]
    def ts(col):                                     # the public file stores the year as 0014 / 0015
        s = df[col].map(lambda v: v if isinstance(v, str) else f"{v.year:04d}{v.strftime('-%m-%d %H:%M:%S')}")
        return pd.to_datetime(s.str.replace(r"^00", "20", regex=True), format="%Y-%m-%d %H:%M:%S")
    df["start_utc"], df["end_utc"] = ts("created"), ts("ended")
    return df

URB = "https://raw.githubusercontent.com/IntelligentSystemsLab/UrbanEV/main/data/"
def load_urban():
    out, src = {}, "GitHub IntelligentSystemsLab/UrbanEV"
    for k in ["volume", "e_price", "s_price", "inf"]:
        hit = [p for p in glob.glob(f"/kaggle/input/**/{k}.csv", recursive=True)]
        if hit: src = "Kaggle input"
        p = hit[0] if hit else fetch(URB + k + ".csv", f"{RAW}/urban_{k}.csv")
        out[k] = pd.read_csv(p) if k == "inf" else pd.read_csv(p, index_col=0, parse_dates=True)
        if k != "inf": out[k].columns = out[k].columns.astype(int)
    PROV["urban"] = src
    return out

W = load_workplace(); U_RAW = load_urban()
assert len(W) == 3395 and W.locationid.nunique() == 25 and W.stationid.nunique() == 105, "unexpected workplace file"
log(PROV); display(W[["start_utc", "end_utc", "kwhtotal", "stationid", "locationid", "facilitytype"]].head(3))

# %% [markdown]
# ### 1.2 Clock check
# The workplace timestamps carry no time zone, and solar output must be aligned with charging. Read as local time, very few sessions would start in the usual arrival hours, which is implausible for a workplace; read as UTC, the main peak falls in the early morning. A second clue would be a one-hour jump in the raw stamps when daylight saving starts. The cell reports both. The UTC reading is an **assumption**: change `CFG["tz_A"]` to `None` to use the raw stamps and see how much it matters.

# %%
wk = W[W.start_utc.dt.dayofweek < 5].copy(); wk["h"] = wk.start_utc.dt.hour + wk.start_utc.dt.minute / 60; wk["day"] = wk.start_utc.dt.date
W["start"] = W.start_utc if CFG["tz_A"] is None else W.start_utc.dt.tz_localize("UTC").dt.tz_convert(CFG["tz_A"]).dt.tz_localize(None)
W["end"] = W.start + (W.end_utc - W.start_utc)
arr_share = [100 * ((z.dt.hour >= 5) & (z.dt.hour < 10)).mean() for z in (wk.start_utc, W.start[wk.index])]
print(f"Weekday sessions starting between 05:00 and 10:00: {arr_share[0]:.0f}% with raw stamps, {arr_share[1]:.0f}% after conversion")
DST = pd.Timestamp("2015-03-08"); fst = wk.sort_values("start_utc").groupby(["userid", "day"], as_index=False).first(); w8 = pd.Timedelta(weeks=8)
pre, post = fst[(fst.start_utc < DST) & (fst.start_utc >= DST - w8)].groupby("userid").h, fst[(fst.start_utc >= DST) & (fst.start_utc < DST + w8)].groupby("userid").h
both = [u for u in pre.groups if u in post.groups and len(pre.get_group(u)) >= 2 and len(post.get_group(u)) >= 2]; dsh = np.array([post.get_group(u).median() - pre.get_group(u).median() for u in both])
print(f"Same drivers, 8 weeks before and after daylight saving: median shift {np.median(dsh):+.2f} h over {len(dsh)} drivers, Wilcoxon p = {stats.wilcoxon(dsh).pvalue:.2f}. UTC predicts about -1 h; with so few drivers this test alone does not settle it.")

# %% [markdown]
# ### 1.3 Cleaning
# Only physically impossible records are removed. **Targets are never capped**, because the upper tail is what the risk-aware game protects against and capping would invalidate coverage.

# %%
KW_MAX = 19.2                                       # highest AC Level 2 rating
W["hrs"] = (W.end - W.start).dt.total_seconds() / 3600
flow = [("raw", len(W))]
W = W[W.kwhtotal > 0]; flow.append(("energy > 0", len(W)))
W = W[W.hrs > 0]; flow.append(("duration > 0", len(W)))
W = W[W.kwhtotal <= KW_MAX * W.hrs]; flow.append((f"mean power <= {KW_MAX} kW", len(W)))
W = W[W.hrs <= 24].reset_index(drop=True); flow.append(("duration <= 24 h", len(W)))
display(pd.DataFrame(flow, columns=["filter", "sessions left"]))

def spread(df, day0, D):
    """Spread each session's energy uniformly over its plug-in time -> kWh per (day, 3 h block)."""
    out = np.zeros(D * T); bh = 24 / T
    s = ((df.start - day0).dt.total_seconds() / 3600 / bh).values; e = s + df.hrs.values / bh
    for a, b, k in zip(s, e, df.kwhtotal.values):
        for i in range(int(a), min(int(math.ceil(b)), D * T)):
            if i >= 0: out[i] += k * (min(b, i + 1) - max(a, i)) / (b - a)
    return out.reshape(D, T)

# %% [markdown]
# ### 1.4 Solar input
# Hourly irradiance comes from NASA POWER when the internet is on (Shenzhen is the true location for Case B; Chicago is an **assumed** location for Case A). If the service cannot be reached, a clear-sky model with autocorrelated cloudiness is used and labelled as such. The forecast is the clear-sky envelope times the previous week's mean clearness, so it uses past data only.

# %%
def clearsky(dates, lat):
    n = np.array([d.dayofyear for d in dates])[:, None]; h = np.arange(24)[None] + 0.5
    dec = np.radians(23.45) * np.sin(2 * np.pi * (284 + n) / 365); lat = np.radians(lat)
    return np.clip(np.sin(lat) * np.sin(dec) + np.cos(lat) * np.cos(dec) * np.cos(np.radians(15 * (h - 12))), 0, None)

def irradiance(name, dates, lat, lon, seed):
    cs = clearsky(dates, lat); D = len(dates)
    url = "https://power.larc.nasa.gov/api/temporal/hourly/point?" + urllib.parse.urlencode(dict(
        parameters="ALLSKY_SFC_SW_DWN", community="RE", latitude=lat, longitude=lon, format="JSON",
        start=dates[0].strftime("%Y%m%d"), end=dates[-1].strftime("%Y%m%d"), **{"time-standard": "LST"}))
    try:
        js = json.load(open(fetch(url, f"{RAW}/power_{name}.json", tries=2)))
        s = js["properties"]["parameter"]["ALLSKY_SFC_SW_DWN"]
        g = np.array([[s.get(d.strftime("%Y%m%d") + f"{h:02d}", np.nan) for h in range(24)] for d in dates], float)
        g[g < 0] = np.nan
        if np.isnan(g).mean() > 0.05: raise ValueError("too many gaps")
        g = pd.DataFrame(g).interpolate(axis=1, limit_direction="both").values / 1000.0
        PROV["pv_" + name] = f"NASA POWER hourly GHI at ({lat}, {lon})"
    except Exception as e:
        r = np.random.default_rng(seed); z = np.zeros(D)
        for d in range(1, D): z[d] = 0.6 * z[d - 1] + r.normal(0, 0.8)
        k = 0.15 + 0.7 / (1 + np.exp(-1.1 * z - 0.3))
        g = cs * k[:, None] * np.clip(r.normal(1, 0.12, cs.shape), 0.4, 1.4)
        PROV["pv_" + name] = f"SIMULATED clear-sky x AR(1) clearness ({type(e).__name__})"
    block = lambda a: a.reshape(D, T, 24 // T).sum(-1)
    g, cs = block(g), block(cs)
    kt = g.sum(1) / cs.sum(1)
    kf = pd.Series(kt).shift(1).rolling(7, min_periods=1).mean().bfill().values
    return g, cs * kf[:, None]                       # realized output, day-ahead forecast (per kW installed)

# %% [markdown]
# ### 1.5 Building the two cases
# * **Players.** In Case A, a site is a player if it has at least 40 sessions *before the first calibration window*; the remaining sites are pooled by facility type. Player definitions therefore use training data only.
# * **Rolling-origin folds.** Each fold trains on all earlier days, calibrates on the next window and tests on the following 28 days.

# %%
US_HOL = pd.to_datetime(["2014-11-27", "2014-11-28"] + [str(d.date()) for d in pd.date_range("2014-12-24", "2015-01-01")] + ["2015-05-25", "2015-07-03", "2015-07-04", "2015-09-07"])
CN_HOL = pd.DatetimeIndex(list(pd.date_range("2022-09-10", "2022-09-12")) + list(pd.date_range("2022-10-01", "2022-10-07")) + list(pd.date_range("2022-12-31", "2023-01-02")) + list(pd.date_range("2023-01-21", "2023-01-27")))
def calendar(dates, hol):
    D = len(dates); dow = np.array([d.dayofweek for d in dates])
    c = np.zeros((D, T, T + 4), np.float32); c[:, np.arange(T), np.arange(T)] = 1
    c[..., T] = np.sin(2 * np.pi * dow / 7)[:, None]; c[..., T + 1] = np.cos(2 * np.pi * dow / 7)[:, None]
    c[..., T + 2] = (dow >= 5)[:, None]; c[..., T + 3] = np.isin(dates, hol)[:, None]
    return c
def folds(dates, starts, cal_days, test_days=28):
    idx = {d: i for i, d in enumerate(dates)}; out = []
    for s in pd.to_datetime(starts):
        t = idx[s]; out.append(dict(train=np.arange(L, t - cal_days), cal=np.arange(t - cal_days, t), test=np.arange(t, min(t + test_days, len(dates))), start=s))
    return out

def build_A():
    dates = pd.date_range("2014-11-18", "2015-10-04"); D = len(dates)
    fo = folds(dates, ["2015-06-15", "2015-07-13", "2015-08-10", "2015-09-07"], 42)
    cut = dates[fo[0]["cal"][0]]; n = W[W.start < cut].groupby("locationid").size()
    big = n[n >= 40].sort_values(ascending=False).index.tolist(); ft = W.groupby("locationid").facilitytype.first().astype(str)
    groups = [[b] for b in big]; names = [f"Site {i+1}" for i in range(len(big))]
    rest = [l for l in ft.index if l not in big]
    for k, f_ in enumerate(sorted(ft[rest].unique())): groups.append([l for l in rest if ft[l] == f_]); names.append(f"Pool {'ABCDEFGH'[k]}")
    Y = np.stack([spread(W[W.locationid.isin(g)], dates[0], D) for g in groups], 1)
    cap = np.array([W[W.locationid.isin(g)].stationid.nunique() * KW_MAX * 24 / T for g in groups])
    pv, pvf = irradiance("chicago", dates, 41.88, -87.63, 1)
    c = np.array([.08, .08, .11, .13, .16, .19, .14, .09])               # simulated time-of-use energy cost, $/kWh
    c = np.tile(c, (len(groups), 1)); pref = np.full_like(c, 0.30)
    return dict(name="A", title="Case A: workplace", unit="$", Y=Y, dates=dates, cal=calendar(dates, US_HOL), cap=cap, pv=pv, pvf=pvf, folds=fo,
                c=c, pref=pref, players=np.arange(len(groups)), names=names, groups=groups)

def build_B():
    v, e, s, inf = [U_RAW[k] for k in ["volume", "e_price", "s_price", "inf"]]
    dates = pd.date_range(v.index[0].normalize(), v.index[-1].normalize()); D = len(dates)
    fo = folds(dates, ["2022-12-07", "2023-01-04", "2023-02-01"], 35)
    piles = inf.groupby("TAZID").charge_count.sum().reindex(v.columns).values
    bl = lambda a, f_: getattr(np.asarray(a).reshape(D, T, 24 // T, -1), f_)(2)
    Y = bl(v, "sum").transpose(0, 2, 1); tr = fo[0]["train"]; cut = tr[-1] + 1
    kw = Y[:cut].max((0, 2)) / piles / (24 / T); zero = (Y[:cut] == 0).mean((0, 2))
    ok = np.where((zero < .01) & (kw <= 10))[0]                          # quality screen, training days only
    ok = ok[np.argsort(-Y[:cut, ok].mean((0, 2)))]
    zones = ok[np.unique(np.linspace(0, len(ok) - 1, min(CFG["train_zones"], len(ok))).round().astype(int))]
    pl = np.unique(np.linspace(0, len(zones) - 1, CFG["players_B"]).round().astype(int))
    c = bl(e, "mean")[:cut].mean(0).T[zones]; sv = bl(s, "mean")[:cut].mean(0).T[zones]
    pv, pvf = irradiance("shenzhen", dates, 22.54, 114.06, 2)
    print(f"UrbanEV: {len(ok)} of {v.shape[1]} zones pass the screen, {len(zones)} train the forecaster, {len(pl)} play the game")
    return dict(name="B", title="Case B: UrbanEV", unit="CNY", Y=Y[:, zones], dates=dates, cal=calendar(dates, CN_HOL), cap=piles[zones] * 20.0 * 24 / T, pv=pv, pvf=pvf,
                folds=fo, c=c, pref=c + sv, players=pl, names=[f"Zone {v.columns[z]}" for z in zones[pl]], zones=zones)

DS = {"A": build_A(), "B": build_B()}
for ds in DS.values():
    Yp = ds["Y"][:, ds["players"]]
    print(f"\n{ds['title']}: {len(ds['players'])} players, {len(ds['dates'])} days, {100*(Yp>0).mean():.1f}% of player-blocks active, "
          f"max load / capacity bound = {(Yp.max((0,2))/ds['cap'][ds['players']]).max():.2f}")
    assert (Yp.max((0, 2)) <= ds["cap"][ds["players"]]).all()
    for i, f_ in enumerate(ds["folds"]): print(f"  fold {i+1}: train {len(f_['train'])} d, calibrate {len(f_['cal'])} d, test {ds['dates'][f_['test'][0]].date()} to {ds['dates'][f_['test'][-1]].date()}")
print(); print(json.dumps(PROV, indent=1))

# %% [markdown]
# ## 2. Forecasters
# Day-ahead: all eight blocks of a day are predicted from data up to the previous midnight. Three families are trained, **LightGBM** quantile regression, an **LSTM** encoder–decoder, and a compact **temporal fusion transformer** (variable selection, gated residual networks, interpretable attention), plus a blended ensemble. Blend weights are fitted on the last 15% of the *training* days, never on calibration or test days, and may include *climatology* (recent same-block quantiles), which is a hard reference to beat on sparse data.
#
# All features are a differentiable function of the raw meter history, which is what makes the attack model in Section 6 physically meaningful.

# %%
Q_T = torch.tensor(TAUS, dtype=torch.float32, device=DEV)
def make_samples(ds, days, units):
    d, j = np.meshgrid(days, units, indexing="ij"); d, j = d.ravel(), j.ravel()
    H = np.stack([ds["Y"][d - k, j] for k in range(L, 0, -1)], 1).astype(np.float32)   # (B, L, T), oldest first
    idx = d[:, None] - np.arange(L, 0, -1)[None]
    return dict(H=H, y=ds["Y"][d, j].astype(np.float32), cal=ds["cal"][d], hcal=ds["cal"][idx], j=j, d=d)

def features(H, cal, hcal, floor):
    """H: raw kWh history (B, L, T). Returns scale, normalized history and per-block tabular features."""
    sc = 0.5 * H.mean((1, 2)) + 0.5 * H[:, -7:].mean((1, 2)); sc = torch.sqrt(sc ** 2 + floor ** 2)
    h = H / sc[:, None, None]
    we = hcal[:, :, 0, T + 2]; today = cal[:, 0, T + 2]
    same = (we == today[:, None]).float() + 1e-3; same = same / same.sum(1, keepdim=True)
    m7, m21 = h[:, -7:].mean(1), h.mean(1)
    f = [h[:, -1], h[:, -2], h[:, -7], h[:, -14], (h[:, -7] + h[:, -14] + h[:, -21]) / 3, m7, m21,
         (same[:, :, None] * h).sum(1), h.max(1).values, h.std(1), (h > 1e-6).float().mean(1),
         h[:, -1].mean(1, keepdim=True).expand(-1, T), m7.mean(1, keepdim=True).expand(-1, T), torch.log(sc)[:, None].expand(-1, T)]
    return sc, h, torch.cat([torch.stack(f, -1), cal], -1)
NF = 14 + T + 4

class GRN(nn.Module):
    def __init__(s, i, d, o=None, p=.1):
        super().__init__(); o = o or d
        s.a, s.b, s.g, s.n = nn.Linear(i, d), nn.Linear(d, d), nn.Linear(d, 2 * o), nn.LayerNorm(o); s.k = nn.Linear(i, o) if i != o else nn.Identity(); s.p = nn.Dropout(p)
    def forward(s, x): return s.n(s.k(x) + F.glu(s.g(s.p(s.b(F.elu(s.a(x)))))))
class VSN(nn.Module):
    """Variable selection: a softmax weight per input variable."""
    def __init__(s, nv, d):
        super().__init__(); s.w = nn.Parameter(torch.randn(nv, d) * .1); s.b = nn.Parameter(torch.zeros(nv, d)); s.sel = GRN(nv, d, nv); s.out = GRN(d, d)
    def forward(s, x):
        a = torch.softmax(s.sel(x), -1); return s.out(((x[..., None] * s.w + s.b) * a[..., None]).sum(-2)), a
class TFT(nn.Module):
    def __init__(s, nj, d=48, heads=4):
        super().__init__(); s.emb = nn.Embedding(nj, d); s.ve, s.vd = VSN(1 + T + 4, d), VSN(NF, d)
        s.enc, s.dec = nn.LSTM(d, d, batch_first=True), nn.LSTM(d, d, batch_first=True); s.g1 = GRN(2 * d, d)
        s.att = nn.MultiheadAttention(d, heads, dropout=.1, batch_first=True); s.g2, s.g3 = GRN(2 * d, d), GRN(d, d); s.o = nn.Linear(d, NQ + 1); s.sk = nn.Parameter(torch.ones(NQ + 1) * .7)
    def forward(s, h, hcal, f, j, full=False):
        B = h.shape[0]; e = s.emb(j); xe = torch.cat([h[:, -14:, :, None], hcal[:, -14:]], -1).reshape(B, 14 * T, -1)
        ze, _ = s.ve(torch.sign(xe) * torch.log1p(xe.abs())); zd, wd = s.vd(torch.sign(f) * torch.log1p(f.abs()))
        he, st = s.enc(ze, (e[None], e[None].contiguous())); hd, _ = s.dec(zd, st)
        q = s.g1(torch.cat([hd + zd, e[:, None].expand(-1, T, -1)], -1)); a, wa = s.att(q, he, he)
        o = s.o(s.g3(s.g2(torch.cat([q, a], -1)))) + s.sk * f[..., 7:8]; return (o, wd, wa) if full else o
class LSTMNet(nn.Module):
    def __init__(s, nj, d=64):
        super().__init__(); s.emb = nn.Embedding(nj, 16); s.enc = nn.LSTM(1 + T + 4, d, batch_first=True); s.dec = nn.LSTM(NF + 16, d, batch_first=True)
        s.o = nn.Sequential(nn.Linear(d, d), nn.ELU(), nn.Dropout(.1), nn.Linear(d, NQ + 1)); s.sk = nn.Parameter(torch.ones(NQ + 1) * .7)
    def forward(s, h, hcal, f, j):
        B = h.shape[0]; xe = torch.cat([h[:, -14:, :, None], hcal[:, -14:]], -1).reshape(B, 14 * T, -1); _, st = s.enc(torch.sign(xe) * torch.log1p(xe.abs()))
        z, _ = s.dec(torch.cat([torch.sign(f) * torch.log1p(f.abs()), s.emb(j)[:, None].expand(-1, T, -1)], -1), st); return s.o(z) + s.sk * f[..., 7:8]

def pin(q, y, tau): u = y - q; return torch.maximum(tau * u, (tau - 1) * u)
def loss_fn(o, y, w): return ((pin(o[..., :NQ], y[..., None], Q_T).mean(-1) + 0.1 * F.smooth_l1_loss(o[..., NQ], y, reduction="none", beta=3.)) * w[:, None]).mean()
tt = lambda a, dt=torch.float32: torch.as_tensor(np.asarray(a), dtype=dt, device=DEV)

class Forecaster:
    """GBM + LSTM + TFT trained on one fold with one seed. predict() maps raw history to quantiles and a mean, in kWh."""
    def __init__(s, ds, fold, seed, adv=0.0):
        s.ds, s.adv, s.seed = ds, adv, seed; units = np.arange(ds["Y"].shape[1]); tr = fold["train"]; nv = max(7, int(.15 * len(tr)))
        s.floor = 0.05 * ds["Y"][:tr[-1] + 1].mean((0, 2)) + 0.02 * ds["Y"][:tr[-1] + 1].mean() + 1e-6
        s.floor = np.minimum(s.floor, ds["Y"][:tr[-1] + 1].mean())
        A, V = make_samples(ds, tr[:-nv], units), make_samples(ds, tr[-nv:], units)
        s.nets = {k: s._fit_net(c, A, V) for k, c in (("LSTM", LSTMNet), ("TFT", TFT))}; s.gbm = s._fit_gbm(A, V); s.w = s._blend(V)
    def _feat(s, S, H=None):
        fl = tt(s.floor[S["j"]]); return features(tt(S["H"]) if H is None else H, tt(S["cal"]), tt(S["hcal"]), fl)
    def _fit_net(s, cls, A, V):
        seed_all(s.seed); m = cls(s.ds["Y"].shape[1]).to(DEV); bs = 256 if len(A["y"]) < 6000 else 512
        H, cal, hc, y, j, fl = tt(A["H"]), tt(A["cal"]), tt(A["hcal"]), tt(A["y"]), tt(A["j"], torch.long), tt(s.floor[A["j"]])
        n = len(y); ep = CFG["epochs"]; opt = torch.optim.AdamW(m.parameters(), 2e-3, weight_decay=1e-2); sch = torch.optim.lr_scheduler.OneCycleLR(opt, 4e-3, total_steps=ep * math.ceil(n / bs))
        with torch.no_grad(): sbar = features(H, cal, hc, fl)[0].mean()
        vsc, vh, vf = s._feat(V); vy = tt(V["y"]) / vsc[:, None]; vj, vhc = tt(V["j"], torch.long), tt(V["hcal"]); best, bst, bad = 1e9, None, 0
        for e in range(ep):
            m.train(); pm = torch.randperm(n, device=DEV)
            for k in range(0, n, bs):
                i = pm[k:k + bs]; Hi = H[i]
                if s.adv > 0 and torch.rand(1).item() < .5:                      # FGSM adversarial training on meter readings
                    Hi = fgsm(m, Hi, cal[i], hc[i], fl[i], j[i], s.adv)
                sc, h, f = features(Hi, cal[i], hc[i], fl[i]); w = (sc / sbar).clamp(.1, 3) if s.ds["name"] == "A" else torch.ones_like(sc)
                l = loss_fn(m(h, hc[i], f, j[i]), y[i] / sc[:, None], w); opt.zero_grad(); l.backward(); nn.utils.clip_grad_norm_(m.parameters(), 1.); opt.step(); sch.step()
            m.eval()
            with torch.no_grad(): v = np.mean([pin(m(vh[k:k+2048], vhc[k:k+2048], vf[k:k+2048], vj[k:k+2048])[..., :NQ], vy[k:k+2048, :, None], Q_T).mean().item() for k in range(0, len(vy), 2048)])
            if v < best: best, bst, bad = v, {k: t.detach().clone() for k, t in m.state_dict().items()}, 0
            else: bad += 1
            if bad >= 15: break
        m.load_state_dict(bst); return m.eval()
    def _tab(s, S, H=None):
        with torch.no_grad(): sc, _, f = s._feat(S, H)
        return sc.cpu().numpy(), np.concatenate([f.cpu().numpy(), np.repeat(S["j"][:, None, None], T, 1).astype(np.float32)], -1).reshape(-1, NF + 1)
    def _fit_gbm(s, A, V):
        sc, X = s._tab(A); y = (A["y"] / sc[:, None]).ravel(); w = np.repeat(np.clip(sc / sc.mean(), .1, 3) if s.ds["name"] == "A" else np.ones_like(sc), T)
        base = dict(n_estimators=CFG["gbm_trees"], learning_rate=.04, num_leaves=15, min_child_samples=40, subsample=.8, subsample_freq=1, colsample_bytree=.7, reg_lambda=1., random_state=s.seed, verbose=-1, n_jobs=-1)
        return [lgb.LGBMRegressor(objective="quantile", alpha=float(q), **base).fit(X, y, sample_weight=w) for q in TAUS] + [lgb.LGBMRegressor(objective="regression", **base).fit(X, y, sample_weight=w)]
    def _blend(s, V, steps=24):
        """Greedy forward selection of blend weights (Caruana et al., 2004) on held-out training days."""
        o = s._members(V); sc = s._feat(V)[0].cpu().numpy()[:, None, None]; y = V["y"][..., None] / sc; o = {k: a[..., :NQ] / sc for k, a in o.items() if k != "scale"}
        cnt = {k: 1 for k in o}; tot = sum(o.values()); L_ = lambda q: np.maximum(TAUS * (y - q), (TAUS - 1) * (y - q)).mean()
        for n in range(len(o), len(o) + steps): b = min(o, key=lambda k: L_((tot + o[k]) / (n + 1))); cnt[b] += 1; tot = tot + o[b]
        return {k: v / sum(cnt.values()) for k, v in cnt.items()}
    def predict(s, S, H=None):
        out = s._members(S, H); out["Ensemble"] = sum(w * out[k] for k, w in s.w.items()); return out
    def _members(s, S, H=None):
        H = tt(S["H"]) if H is None else H; out = {"Climatology": climatology(S, H.cpu().numpy())}
        if True:
            sc, X = s._tab(S, H); out["LightGBM"] = np.stack([g.predict(X) for g in s.gbm], -1).reshape(-1, T, NQ + 1) * sc[:, None, None]
        with torch.no_grad():
            sc, h, f = s._feat(S, H); hc, j = tt(S["hcal"]), tt(S["j"], torch.long)
            for k, m in s.nets.items(): out[k] = torch.cat([m(h[a:a+2048], hc[a:a+2048], f[a:a+2048], j[a:a+2048]) for a in range(0, len(h), 2048)]).mul(sc[:, None, None]).cpu().numpy()
        for k in out: out[k] = np.clip(np.concatenate([np.sort(out[k][..., :NQ], -1), out[k][..., NQ:]], -1), 0, None)
        out["scale"] = sc.cpu().numpy(); return out

def fgsm(m, H, cal, hc, fl, j, eps_rel, steps=1):
    """False-data injection on meter readings: lower the predicted upper quantile within an L-inf budget (kWh)."""
    H0 = H.detach(); eps = (eps_rel * H0.mean((1, 2)))[:, None, None]; ms = m if isinstance(m, (list, tuple)) else [m]
    X = H0.clone(); a = eps if steps == 1 else 2.5 * eps / steps
    with torch.backends.cudnn.flags(enabled=all(k.training for k in ms)):
        for _ in range(steps):
            X.requires_grad_(True); sc, h, f = features(X, cal, hc, fl)
            obj = sum((k(h, hc, f, j)[..., TAUS.tolist().index(.90)] * sc[:, None]).sum() for k in ms)
            g, = torch.autograd.grad(obj, X); X = X.detach() - a * g.sign(); X = torch.minimum(torch.maximum(X, H0 - eps), H0 + eps).clamp(min=0)
    return X.detach()

def climatology(S, H):
    """Quantiles and mean of the same block over the last 21 days, weekday/weekend matched."""
    we, today = S["hcal"][:, :, 0, T + 2], S["cal"][:, 0, T + 2]; out = np.zeros((len(H), T, NQ + 1))
    for d in np.unique(S["d"]):
        i = np.where(S["d"] == d)[0]; h = H[i][:, we[i[0]] == today[i[0]]]; out[i, :, :NQ] = np.moveaxis(np.quantile(h, TAUS, axis=1), 0, -1); out[i, :, NQ] = h.mean(1)
    return out

# %% [markdown]
# ### 2.1 Training all folds and seeds

# %%
FAMS = ["Climatology", "LightGBM", "LSTM", "TFT", "Ensemble"]
def run_fold(ds, k, seed, adv=0.0, keep=False):
    fo = ds["folds"][k]; fc = Forecaster(ds, fo, seed, adv); P = {}
    for part in ("cal", "test"):
        S = make_samples(ds, fo[part], ds["players"]); o = fc.predict(S)
        sh = (len(fo[part]), len(ds["players"]), T)
        P[part] = {f_: o[f_].reshape(*sh, NQ + 1).astype(np.float32) for f_ in FAMS}; P[part]["scale"] = o["scale"].reshape(sh[:2]); P[part]["y"] = S["y"].reshape(sh)
    return (P, fc) if keep else P

PRED, MODELS = {}, {}
for c, ds in DS.items():
    for k in range(len(ds["folds"])):
        for s_ in range(CFG["seeds"]):
            P, fc = run_fold(ds, k, s_, keep=True); PRED[c, k, s_] = P
            if s_ < CFG["stress_seeds"]: MODELS[c, k, s_] = fc
        log(f"{ds['title']}, fold {k+1}/{len(ds['folds'])} trained ({CFG['seeds']} seeds); last blend:", {a: round(b, 2) for a, b in fc.w.items()})
