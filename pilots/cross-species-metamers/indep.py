# Viewers never used to build the pairs: separate recordings, separate networks. Forward passes only.
import sys,torch,numpy as np,signal
from skimage.transform import resize
from openretina.models.core_readout import load_core_readout_from_remote as L
from fast import FastCore; from met import R
signal.alarm(75); torch.set_num_threads(3); torch.manual_seed(0)
n,um=sys.argv[1],float(sys.argv[2]); m=L(n,"cpu").eval(); d=m.data_info
try: core=FastCore(m); core(torch.zeros(1,1,40,60,60))
except Exception as e: print("fast core unavailable:",repr(e)[:80]); core=m.core
W,b=[],[]
for k,p in d["pretrained_performance"].items():
    if n.startswith("sridhar") and float(p.mean())<0.5: continue
    r=m.readout[k]; w=r.features.reshape(-1,r.outdims).T; bb=r.bias; ok=p.flatten()>0.5 if p.numel()==len(bb) else torch.ones(len(bb),dtype=bool); W.append(w[ok]); b.append(bb[ok])
W,b=torch.cat(W),torch.cat(b); h,w=round(450/um),round(600/um); print("cells",len(b),"patch px",h,w,flush=True)
def see(X):
    Y=torch.zeros(len(X),1,40,60,60); y=torch.tensor(np.stack([resize(x,(h,w),anti_aliasing=True) for x in X]),dtype=torch.float32); a,c=(60-h)//2,(60-w)//2
    Y[:,:,30:,a:a+h,c:c+w]=y[:,None,None]
    with torch.no_grad():
        z=core(Y)[:,:,-6:]; q=8; H,V=z.shape[-2:]; z=z[...,max(0,(H-q)//2):(H-q)//2+q,max(0,(V-q)//2):(V-q)//2+q]
        return m.readout.nonlinearity(torch.einsum("ncthw,oc->nothw",z,W)+b[None,:,None,None,None])
base=see(R.numpy()); sd=base.std((0,2,3,4),keepdim=True)+1e-3; f=lambda a,c:(((a-c)/sd)**2).mean((1,2,3,4)); ref=torch.stack([f(base,base.roll(i,0)) for i in(1,2,3)]).mean(0)
i=[0,2]
for s in("marmoset","mouse"):
    x=np.load(f"con_{s}.npz")["x"]; print(f"  {n}: 'same to {s}' pair ->",(f(see(x),base[i])/ref[i]).numpy().round(3),flush=True)
    x=np.load(f"met_{s}.npz")["x"]; print(f"  {n}: plain {s} metamers ->",(f(see(x),base)/ref).numpy().round(3),flush=True)
