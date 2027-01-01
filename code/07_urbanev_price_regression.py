"""UrbanEV: log hourly volume on log total price, zone x hour-of-week and calendar-hour effects, standard errors clustered by zone."""
import sys, numpy as np, pandas as pd
def filled(a, run=4):
    """True where an hour lies on a constant or straight non-zero line of at least `run` hours."""
    dd=np.abs(np.diff(a,2))<1e-6*max(1,a.max()); lin=(dd&(a[1:-1]>0))|(dd&(np.abs(np.diff(a))[:-1]>1e-9)); m=np.zeros(len(a),bool); i=0
    while i<len(lin):
        if lin[i]:
            k=i
            while k<len(lin) and lin[k]: k+=1
            if k-i+2>=run: m[i:k+2]=True
            i=k
        else: i+=1
    return m
def fit(L,X,ok,hw,sweeps=400,tol=1e-10):
    """Remove both sets of effects by alternating means, then regress."""
    T,N=L.shape; W=ok.astype(float); out=[]
    for A in (L,X):
        R=np.where(ok,A,0.)
        for _ in range(sweeps):
            old=R.copy()
            for h in range(168):
                r=hw==h; n=W[r].sum(0); R[r]-=W[r]*np.where(n>0,R[r].sum(0)/np.maximum(n,1),0)
            n=W.sum(1,keepdims=True); R-=W*np.where(n>0,R.sum(1,keepdims=True)/np.maximum(n,1),0)
            if np.abs(R-old).max()<tol: break
        out.append(R)
    y,x=out; b=(x*y).sum()/(x*x).sum(); e=y-b*x; s=(x*e).sum(0); G=(ok.sum(0)>0).sum(); se=np.sqrt(G/(G-1)*(s**2).sum())/(x*x).sum()
    Sxx=(x*x).sum(0); Sxy=(x*y).sum(0); loo=(Sxy.sum()-Sxy)/(Sxx.sum()-Sxx); return b,se,loo.min(),loo.max(),np.sort(Sxx)[::-1][:5].sum()/Sxx.sum()
if __name__=="__main__":
    d=sys.argv[1]; r=lambda f:pd.read_csv(f"{d}/{f}.csv",index_col=0,parse_dates=True); v,p=r("volume"),r("e_price")+r("s_price")
    V,P=v.values.astype(float),p.values.astype(float); keep=(V>0).mean(0)>.8; V,P=V[:,keep],P[:,keep]; hw=(v.index.dayofweek*24+v.index.hour).values
    F=np.stack([filled(V[:,j]) for j in range(V.shape[1])],1); print("zones",V.shape[1],"filled share",F.mean().round(3))
    for nm,ok in (("all hours",(V>0)&(P>0)),("without filled hours",(V>0)&(P>0)&~F)):
        b,se,lo,hi,t5=fit(np.log(np.where(ok,V,1)),np.log(np.where(ok,P,1)),ok,hw); print(f"{nm}: elasticity {b:.3f}, SE {se:.3f}, leave-one-zone-out {lo:.3f} to {hi:.3f}, top five zones {100*t5:.0f}% of price variation, n {ok.sum()}")
