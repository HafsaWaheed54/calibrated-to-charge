"""Table 7: UrbanEV with and without filled-in blocks (one training seed).
Run from the package folder:  python code/04_urbanev_without_filled_blocks.py  (first run downloads the public demand records).
Needs forecasts_one_seed.pkl in data/."""
import os,pickle,time,sys,pathlib
ROOT=pathlib.Path(__file__).resolve().parents[1]; LIB=ROOT/"code/lib"; RES=ROOT/"results/checks"; WORK=ROOT/"work"; WORK.mkdir(exist_ok=True); os.chdir(WORK)
s=(LIB/"p1b.py").read_text(); s=s.replace("10 if FULL else 1, ","10 if FULL else 2, ",1)
i=s.index("PRED, MODELS = {}, {}"); exec(s[:i]); PRED=pickle.load(open(ROOT/"data/forecasts_one_seed.pkl","rb")); CFG["seeds"]=1
exec((LIB/"p2b.py").read_text())
p=(LIB/"p5.py").read_text()
src=p[p.index("def learn_loop"):p.index("KNOWN = {")]
def rep(a,b):
    global src
    assert src.count(a)==1,(src.count(a),a); src=src.replace(a,b)
rep("S = [C.scores(level) for C in cases]; S =","S = [C.scores(level) for C in cases]; S = [(np.where(C.kc, z[0], np.nan), z[1]) for C, z in zip(cases, S)]; S =")
rep("e0 = [C.cal[\"y\"] - C.cal[\"m\"] for C in cases]; V0 = np.stack([(e**2).mean(0) + .05 * (e**2).mean((0, 2))[:, None] + 1e-9 for e in e0]); DE = np.stack([np.maximum((e.sum(-1)**2).mean(0) / ((e**2).mean(0).sum(-1) + 1e-9), 1) for e in e0])",
 "e0 = [np.where(C.kc, C.cal['y'] - C.cal['m'], np.nan) for C in cases]; V0 = np.stack([np.nan_to_num(np.nanmean(e**2, 0), nan=np.nanmean(e**2)) + .05 * np.nanmean(e**2, (0, 2))[:, None] + 1e-9 for e in e0]); DE = np.stack([np.maximum((np.nansum(e, -1)**2).mean(0) / (np.nansum(e**2, -1).mean(0) + 1e-9), 1) for e in e0])")
rep("z = np.sort(w[:, j][:, b].ravel()); n = len(z);","z = w[:, j][:, b].ravel(); z = np.sort(z[~np.isnan(z)]); n = len(z)\n                    if n == 0: U[r, j, b] = base[r][d, j, b]; continue\n                   ")
rep("            S[r][0][S[r][1] + d] = (net[r] - base[r][d]) / C.test[\"sc\"][d]","            S[r][0][S[r][1] + d] = np.where(C.kt[d], (net[r] - base[r][d]) / C.test[\"sc\"][d], np.nan)")
rep("mk = C.G == bool(g);","mk0 = C.G == bool(g); mk = mk0 & C.kt[d];")
rep("alpha" if False else ", -1, al + 20 * gamma), 0)",", -1, al + 20 * gamma), np.where(mk0.any(1), adj[r, :, g], 0))")
rep("zy += (z * y).sum(-1)","kp = np.stack([C.kt[d] for C in cases]); z = z * kp; y = y * kp; zy += (z * y).sum(-1)")
exec(src)
B=DS["B"]; v=U_RAW["volume"].rename(columns=str)
def filled(a,run=4):
    dd=np.abs(np.diff(a,2))<1e-6*max(1,a.max()); lin=(dd&(a[1:-1]>0))|(dd&(np.abs(np.diff(a))[:-1]>1e-9)); m=np.zeros(len(a),bool); i=0
    while i<len(lin):
        if lin[i]:
            k=i
            while k<len(lin) and lin[k]: k+=1
            if k-i+2>=run: m[i:k+2]=True
            i=k
        else: i+=1
    return m
z=[n.split()[-1] for n in B["names"]]; F=np.stack([filled(v[c].values) for c in z],1).reshape(-1,24,len(z)); KB=~F.reshape(len(F),T,24//T,len(z)).any(2).transpose(0,2,1)
YY=np.stack([v[c].values for c in z],1).reshape(-1,T,24//T,len(z)).sum(2).transpose(0,2,1)
print("RUN alignment max error",np.abs(YY-B["Y"][:,B["players"]]).max(),"| days",len(KB),len(B["dates"]),"| blocks kept",KB.mean().round(3),"by block",KB.mean((0,1)).round(2).tolist(),flush=True)
ME={"Fixed":{},"Plain":dict(est="ols"),"No calib":dict(est="nw",raw=True),"Proposed":dict(est="nw")}
out=[]
for mode in ("all blocks","without filled blocks"):
    cs=[Case(B,k,PRED["B",k,0]) for k in range(len(B["folds"]))]
    for C in cs:
        g=lambda q:KB[np.asarray(C.fo[q])] if mode!="all blocks" else np.ones((len(C.fo[q]),)+KB.shape[1:],bool)
        C.kc,C.kt=g("cal"),g("test"); assert C.kt.shape==C.test["y"].shape; C.score=KB[np.asarray(C.fo["test"])]
    for sn,h in responses(len(cs[0].E)).items():
        for nm,kw in ME.items():
            r=learn_loop(cs,h,**kw)
            for k,(C,q) in enumerate(zip(cs,r)):
                n=len(q["profit"]); K=C.score[:n]; rev=(C.ec[0][None]*C.test["y"][:n])
                out.append(dict(mode=mode,response=sn,method=nm,fold=k,p_all=100*(q["profit"].sum(-1)/C.norm).mean(),u_all=100*q["unmet"].sum()/q["demand"].sum(),p_keep=100*np.mean((q["profit"]*K).sum((0,2))/(rev*K).sum((0,2))),u_keep=100*(q["unmet"]*K).sum()/(q["demand"]*K).sum(),bh=np.median(q["bh"][-1])))
        pd.DataFrame(out).to_csv(RES/"urbanev_without_filled_blocks.csv",index=False)
    print("RUN",mode,"done",round(time.time()-T0),flush=True)
