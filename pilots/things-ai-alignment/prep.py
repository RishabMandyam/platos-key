import numpy as np,pandas as pd,scipy.io,time
t=time.time()
d=pd.read_csv("triplets.csv",sep="\t",usecols=["image1","image2","image3","choice","RT","noise_ceiling","subject_id","HIT_nr","age","gender"],dtype={"image1":"int16","image2":"int16","image3":"int16"},low_memory=False)
print(len(d),"rows",d.subject_id.nunique(),"people",round(time.time()-t),"s"); print(d.age.describe().round(1).to_dict()); print(d.gender.value_counts().to_dict())
s=scipy.io.loadmat("sortind.mat"); k=[x for x in s if x[0]!="_"][0]; si=s[k].ravel().astype(int); mp=np.zeros(1856,int); mp[si]=np.arange(1854)
T=np.stack([mp[d[f"image{i}"].values] for i in (1,2,3)],1); c=pd.to_numeric(d.choice,errors="coerce").values-1
ok=np.isfinite(c); sub,names=pd.factorize(d.subject_id)
np.savez("trip.npz",T=T[ok].astype("int16"),c=c[ok].astype("int8"),sub=sub[ok],hit=pd.to_numeric(d.HIT_nr,errors="coerce").fillna(0).values[ok].astype(int),nc=d.noise_ceiling.values[ok],age=pd.to_numeric(d.age,errors="coerce").values[ok],rt=pd.to_numeric(d.RT,errors="coerce").values[ok])
def pred(E,T,cos):
    E=E/np.linalg.norm(E,axis=1,keepdims=True) if cos else E
    S=E@E.T; a,b,c=T.T; return np.argmax(np.stack([S[b,c],S[a,c],S[a,b]],1),1)
E=np.loadtxt("spose66.txt"); W=scipy.io.loadmat("sensevec.mat")["sensevec_augmented"]; W=np.nan_to_num(W); W[np.linalg.norm(W,axis=1)==0]=1e-6
TT=T[ok]; cc=c[ok]; pc=pred(E,TT,False); pw=pred(W,TT,True); print("crowd model acc",(pc==cc).mean().round(4),"word model acc",(pw==cc).mean().round(4),"chance .333"); np.savez("preds.npz",crowd=pc.astype("int8"),word=pw.astype("int8"))
print("total",round(time.time()-t),"s")
