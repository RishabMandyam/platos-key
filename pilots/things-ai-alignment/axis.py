import numpy as np,scipy.io
from scipy.stats import spearmanr
z=np.load("trip.npz"); T,c,sub,hit=z["T"],z["c"],z["sub"],z["hit"]; n=sub.max()+1; rng=np.random.default_rng(1)
W=np.nan_to_num(scipy.io.loadmat("sensevec.mat")["sensevec_augmented"]); W[np.linalg.norm(W,axis=1)==0]=1e-6
def P(E):
    E=E-E.mean(0); E=E/np.linalg.norm(E,axis=1,keepdims=True); S=E@E.T; a,b,d=T.T; s=np.stack([S[b,d],S[a,d],S[a,b]],1); q=np.sort(s,1); return s.argmax(1),(q[:,2]-q[:,1])/S.std()
crowd=np.load("preds.npz")["crowd"]; M={"word":P(W),"dino":P(np.load("emb_dino.npy")),"resnet":P(np.load("emb_resnet.npy"))}
for k,(p,_) in M.items(): print(k,"acc",(p==c).mean().round(4))
def split(vis,txt,minT,label,extra=None):
    pv,mv=M[vis]; pt,mt=M[txt]; dis=(pv!=pt)&((c==pv)|(c==pt)); 
    if extra is not None: dis&=(mv>extra)&(mt>extra)
    tot=np.bincount(sub,minlength=n); y=(c==pt).astype(float); R=[];N=[]
    for h in (0,1):
        m=dis&(hit%2==h); N.append(np.bincount(sub[m],minlength=n)); R.append(np.bincount(sub[m],y[m],n)/np.maximum(N[-1],1))
    ag=(pv==pt); care=np.bincount(sub[ag],(c==pv)[ag].astype(float),n)/np.maximum(np.bincount(sub[ag],minlength=n),1)
    k=(tot>=minT)&(N[0]>=20)&(N[1]>=20); X=np.stack([np.ones(n),care,care**2],1)
    res=lambda v:v[k]-X[k]@np.linalg.lstsq(X[k],v[k],rcond=None)[0]
    pool=(R[0]*N[0]+R[1]*N[1])/np.maximum(N[0]+N[1],1); rr=np.corrcoef(res(R[0]),res(R[1]))[0,1]
    # true between-person spread: covariance of the two halves (noise-free)
    sd=np.sqrt(max(0,np.cov(res(R[0]),res(R[1]))[0,1])); p=pool[k].mean()
    q30=sd**2/(sd**2+p*(1-p)/30); q60=sd**2/(sd**2+p*(1-p)/60)
    print(f"{label}: people {k.sum()} usable trials {dis.mean():.3f} | sides with text {p:.3f} | split-half {np.corrcoef(R[0][k],R[1][k])[0,1]:.3f}, after care {rr:.3f} | true spread SD {sd:.3f} | expected r with truth for 30-trial quiz {np.sqrt(q30):.2f}, 60 {np.sqrt(q60):.2f}")
    return k,res(pool),pool
for v in ("dino","resnet"):
    for mt in (200,1000): split(v,"word",mt,f"{v} vs word, >={mt}")
split("dino","word",1000,"dino vs word, both confident",0.5)
k1,r1,_=split("dino","word",1000,"-"); k2,r2,_=split("resnet","word",1000,"-"); a=np.full(n,np.nan); b=a.copy(); a[k1]=r1; b[k2]=r2; q=np.isfinite(a)&np.isfinite(b); print("same people ranked by dino- and resnet-based score: r",np.corrcoef(a[q],b[q])[0,1].round(3))
k,r,_=split("dino","resnet",1000,"dino vs resnet (does it matter WHICH vision AI)")
