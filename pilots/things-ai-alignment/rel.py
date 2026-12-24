import numpy as np,sys
z=np.load("trip.npz"); p=np.load("preds.npz"); c,sub,hit,nc=z["c"],z["sub"],z["hit"],z["nc"]; crowd=p["crowd"]; ai=p[sys.argv[1] if len(sys.argv)>1 else "word"]
rng=np.random.default_rng(0); n=sub.max()+1
agree=crowd==ai; dis=~agree
def rate(mask,num): 
    a=np.bincount(sub[mask],num[mask].astype(float),n); b=np.bincount(sub[mask],minlength=n); return a/np.maximum(b,1),b
print("models disagree on",dis.mean().round(3)); 
chose_ai=(c==ai); chose_cr=(c==crowd); side=dis&(chose_ai|chose_cr)
print("on disagreements: people pick crowd",chose_cr[dis].mean().round(3),"AI",chose_ai[dis].mean().round(3))
for minT in (200,1000):
    tot=np.bincount(sub,minlength=n); keep=tot>=minT
    h=hit%2  # split by HIT so halves come from different sittings
    A=[rate(side&(h==k),chose_ai)[0] for k in (0,1)]; NA=[rate(side&(h==k),chose_ai)[1] for k in (0,1)]
    C=[rate(agree&(h==k),chose_cr)[0] for k in (0,1)]
    k=keep&(NA[0]>=20)&(NA[1]>=20)
    r=np.corrcoef(A[0][k],A[1][k])[0,1]
    def res(y,x): X=np.stack([np.ones(k.sum()),x[k],x[k]**2],1); return y[k]-X@np.linalg.lstsq(X,y[k],rcond=None)[0]
    # carefulness from the OTHER trials (where the models agree), pooled for a cleaner control
    Call=rate(agree,chose_cr)[0]
    r2=np.corrcoef(res(A[0],Call),res(A[1],Call))[0,1]
    # null: same people, choices redrawn from one shared probability per carefulness-matched fit
    X=np.stack([np.ones(n),Call,Call**2],1); w=np.linalg.lstsq(X[k],((A[0]+A[1])/2)[k],rcond=None)[0]; ph=np.clip(X@w,0,1)
    nul=[]
    for _ in range(50):
        B=[rng.binomial(NA[j],ph)/np.maximum(NA[j],1) for j in (0,1)]; nul.append(np.corrcoef(res(B[0],Call),res(B[1],Call))[0,1])
    pool=(A[0]*NA[0]+A[1]*NA[1])/np.maximum(NA[0]+NA[1],1); full=res(pool,Call)
    print(f"min {minT} trials: {k.sum()} people | split-half r raw {r:.3f} | after carefulness {r2:.3f} (null {np.mean(nul):.3f} +- {np.std(nul):.3f}) | AI-side rate p5/p50/p95",np.percentile(pool[k],[5,50,95]).round(3),"| care reliability",np.corrcoef(C[0][k],C[1][k])[0,1].round(3))
age=z["age"]; a=np.full(n,np.nan); m=np.isfinite(age)&(age>=18)&(age<=90)
s=np.bincount(sub[m],age[m],n); q=np.bincount(sub[m],minlength=n); a[q>0]=s[q>0]/q[q>0]
k=(np.bincount(sub,minlength=n)>=200)&np.isfinite(a)&(np.bincount(sub[side],minlength=n)>=40)
Call=rate(agree,chose_cr)[0]; P=rate(side,chose_ai)[0]; X=np.stack([np.ones(n),Call,Call**2],1); R=P-X@np.linalg.lstsq(X[k],P[k],rcond=None)[0]
from scipy.stats import spearmanr
print("age vs AI-side after carefulness: n",k.sum(),spearmanr(a[k],R[k])," age vs carefulness",spearmanr(a[k],Call[k]))
