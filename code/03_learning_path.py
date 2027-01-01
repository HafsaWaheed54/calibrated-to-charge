"""Daily estimates, bounds and sales behind Figures 6 and 7 (one training seed).
Run from the package folder:  python code/03_learning_path.py  (first run downloads the public demand records).
Needs forecasts_one_seed.pkl in data/."""
import os,pickle,time,sys,pathlib
ROOT=pathlib.Path(__file__).resolve().parents[1]; LIB=ROOT/"code/lib"; RES=ROOT/"results/checks"; WORK=ROOT/"work"; WORK.mkdir(exist_ok=True); os.chdir(WORK)
s=(LIB/"p1b.py").read_text(); s=s.replace("10 if FULL else 1, ","10 if FULL else 2, ",1)
i=s.index("PRED, MODELS = {}, {}"); exec(s[:i]); PRED=pickle.load(open(ROOT/"data/forecasts_one_seed.pkl","rb")); CFG["seeds"]=1
exec((LIB/"p2b.py").read_text())
p=(LIB/"p5.py").read_text()
a=p.index("def learn_loop"); b=p.index("KNOWN = {"); src=p[a:b]
src=src.replace('demand=o["demand"]))','demand=o["demand"], U=U.copy(), x=x.copy(), m=m.copy(), y=f("y", d), pv=pv, pvf=pvf, net=net.copy()))')
# the implied base demand is computed after the line above, so store it once it exists
src=src.replace(', net=net.copy()))','))').replace('        miss = o["unmet"] > 0 if shortfall','        rs[-1]["net"] = net.copy()\n        miss = o["unmet"] > 0 if shortfall')
exec(src)
import numpy as np
out={"keys":{c:list(DS[c].keys()) for c in DS},"names":{c:list(DS[c].get("names",[])) for c in DS}}
for c in DS:
    cs=[Case(DS[c],k,PRED[c,k,0]) for k in range(len(DS[c]["folds"]))]; R=responses(len(cs[0].E))
    for sn in ("As assumed (1.2)","Weak (0.4)","Stronger (1.6)"):
        for e in ("ols","nw"):
            t0=time.time(); r=learn_loop(cs,R[sn],est=e)
            out[c,sn,e]=[{k:np.asarray(v,dtype=np.float32) for k,v in q.items()} for q in r]
            print("RUN",c,sn,e,"final beta median",np.round(np.median(np.concatenate([q["bh"][-1] for q in r])),2),"unmet %.2f"%np.mean([100*q["unmet"].sum()/q["demand"].sum() for q in r]),"profit %.2f"%np.mean([100*(q["profit"].sum(-1)/C.norm).mean() for q,C in zip(r,cs)]),round(time.time()-t0),"s",flush=True)
            pickle.dump(out,open(RES/"learning_path.pkl","wb"))
print("RUN keys",out["keys"])
