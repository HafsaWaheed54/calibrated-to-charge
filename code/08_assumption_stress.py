"""Stress tests of the assumptions: wrong cross-price response, unlogged turned-away drivers, stronger reactions, other starting values (one training seed).
Run from the package folder:  python code/08_assumption_stress.py A   (and B)"""
import os,pickle,time,sys,pathlib
ROOT=pathlib.Path(__file__).resolve().parents[1]; LIB=ROOT/"code/lib"; RES=ROOT/"results/checks"; WORK=ROOT/"work"; WORK.mkdir(exist_ok=True); os.chdir(WORK); case=sys.argv[1]
s=(LIB/"p1b.py").read_text(); s=s.replace("10 if FULL else 1, ","10 if FULL else 2, ",1)
i=s.index("PRED, MODELS = {}, {}"); exec(s[:i]); PRED=pickle.load(open(ROOT/"data/forecasts_one_seed.pkl","rb")); CFG["seeds"]=1
exec((LIB/"p2b.py").read_text())
p=(LIB/"p5.py").read_text(); src=p[p.index("def learn_loop"):p.index("KNOWN = {")]
def rep(a,b):
    global src
    assert src.count(a)==1,(src.count(a),a); src=src.replace(a,b)
# seen: 'all' demand is logged | 'served' only served energy is known | 'soldout' served energy plus the fact that a block sold out
rep("known=None, level=.9):","known=None, level=.9, seen='all'):")
rep("        net = f(\"net\", d) if true_base else o[\"demand\"] /","        so = o['unmet'] > 1e-9; obs = o['demand'] if seen == 'all' else o['demand'] - o['unmet']\n        net = f(\"net\", d) if true_base else obs /")
rep("else net > U + 1e-9\n","else net > U + 1e-9\n        if seen == 'soldout': miss = miss | so; net = np.where(so, np.maximum(net, U), net)\n")
rep("z, y = -m * (x - 1), o[\"demand\"] - m * (1 + de * (rv - 1));","z, y = -m * (x - 1), obs - m * (1 + de * (rv - 1)); kp = ~so if seen == 'soldout' else np.ones_like(so); z, y = z * kp, y * kp;")
exec(src)
def week_ci(x,n=4000,b=7):
    r=np.random.default_rng(0); nb=math.ceil(len(x)/b); i=(r.integers(0,len(x)-b+1,(n,nb))[...,None]+np.arange(b)).reshape(n,-1)[:,:len(x)]; return np.percentile(x[i].mean(1),[2.5,97.5])
lin=lambda b,de: (lambda d,x,rv: np.clip(1-b*(x-1)+de*(rv-1),0,None))
S=[("Base",1.2,.4,1.2,"all"),("Base",.4,.4,1.2,"all")]
S+=[("Cross-price",b,de,1.2,"all") for de in (0.,.2,.6,.8) for b in (1.2,.4)]
S+=[("Strong",b,.4,1.2,"all") for b in (2.,2.5)]
S+=[("Start",b,.4,b0,"all") for b0 in (.6,1.8) for b in (.4,1.2,1.6)]
S+=[("Unlogged",b,.4,1.2,sn) for sn in ("served","soldout") for b in (1.2,.4)]
ME={"Fixed":{},"Plain":dict(est="ols"),"No calib.":dict(est="nw",raw=True),"Proposed":dict(est="nw")}
cs=[Case(DS[case],k,PRED[case,k,0]) for k in range(len(DS[case]["folds"]))]; rows=[]
for test,b,de,b0,seen in S:
    CFG["beta"]=b0; day={}; u={}
    for nm,kw in ME.items():
        r=learn_loop(cs,lin(b,de),seen=seen,**kw); day[nm]=np.concatenate([100*(q["profit"].sum(-1)/C.norm).mean(-1) for q,C in zip(r,cs)]); fo=[100*(q["profit"].sum(-1)/C.norm).mean() for q,C in zip(r,cs)]
        u[nm]=np.mean([100*q["unmet"].sum()/q["demand"].sum() for q in r]); rows.append(dict(case=case,test=test,true_beta=b,true_delta=de,start=b0,seen=seen,method=nm,profit=np.mean(fo),unmet=u[nm],blocks_short=np.mean([100*(q["unmet"]>1e-9).mean() for q in r]),learned=np.median(np.concatenate([q["bh"][-1] for q in r]))))
    for ref in ("Fixed","Plain"):
        d=day["Proposed"]-day[ref]; lo,hi=week_ci(d); rows[-1].update({f"vs_{ref}":d.mean(),f"vs_{ref}_lo":lo,f"vs_{ref}_hi":hi})
    pd.DataFrame(rows).to_csv(RES/f"assumption_stress_{case}.csv",index=False); print("RUN",case,test,b,de,b0,seen,round(time.time()-T0),flush=True)
