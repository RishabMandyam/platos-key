import sys,time,json,pickle,warnings,numpy as np,torch; warnings.filterwarnings("ignore")
from openretina.models.core_readout import load_core_readout_model as L
torch.set_num_threads(2); src,budget=sys.argv[1],float(sys.argv[2]); N=("cnn","cnn_old","gru","lnp")
M={n:L(n+".ckpt","cpu").eval() for n in N}; [p.requires_grad_(False) for m in M.values() for p in m.parameters()]
P={n:torch.cat([m.data_info["pretrained_performance"][k].flatten() for k in m.data_info["n_neurons_dict"]]) for n,m in M.items()}
assert len({tuple(m.data_info["n_neurons_dict"].items()) for m in M.values()})==1
ok=torch.where(torch.stack([P[n] for n in("cnn","cnn_old","gru")]).min(0).values>0.5)[0]; g=torch.Generator().manual_seed(0); ok=ok[torch.randperm(len(ok),generator=g)]; opt,held=ok[::2],ok[1::2]
d=pickle.load(open("rgc_natstim_18x16_joint_normalized_2024-01-11.pkl","rb")); te=torch.as_tensor(d["test"]).float()
C=torch.stack([te[:,s:s+60] for s in range(15,750-60,75)][:8]); lo,hi=te.amin((1,2,3)).view(1,2,1,1,1),te.amax((1,2,3)).view(1,2,1,1,1)
with torch.no_grad(): full={n:M[n](te[None])[0] for n in N}; base={n:M[n](C) for n in N}
sd={n:full[n].std(0)+1e-3 for n in N}
def e(n,r,b,c): return (((r-b)/sd[n])[...,c]**2).mean((1,2))
ref={n:torch.stack([(((base[n]-base[n].roll(i,0))/sd[n])**2).mean(1) for i in(1,2,3)]).mean(0) for n in N}
def score(x,c): 
    with torch.no_grad(): return {n:(e(n,M[n](x),base[n],c)/ref[n][:,c].mean(1)).tolist() for n in N}
def scr(x):
    f=np.fft.fftn((x-C).numpy(),axes=(2,3,4)); q=np.random.default_rng(1).standard_normal(x.shape); z=np.real(np.fft.ifftn(np.abs(f)*np.exp(1j*np.angle(np.fft.fftn(q,axes=(2,3,4)))),axes=(2,3,4))); return C+torch.tensor(z,dtype=torch.float32)
out=dict(cells=len(ok),perf={n:float(P[n][ok].mean()) for n in N},frac=float(len(ok)/3144))
if src=="cnn": out["natural_agreement"]={f"{a}|{b}":float(np.median([np.corrcoef(full[a][:,i],full[b][:,i])[0,1] for i in ok.tolist()])) for a in N for b in N if a<b}
for init in("other_clip","noise"):
    torch.manual_seed(0); x=(C.roll(4,0) if init=="other_clip" else 0.5*torch.randn_like(C)).clone().clamp(lo,hi).requires_grad_(True); o=torch.optim.Adam([x],lr=.05); t=time.time(); i=0
    while time.time()-t<budget/2:
        for q in o.param_groups: q["lr"]=.05*max(.1,1-2*(time.time()-t)/budget)
        o.zero_grad(); l=(e(src,M[src](x),base[src],opt)/ref[src][:,opt].mean(1)).sum(); l.backward(); o.step(); i+=1
        with torch.no_grad(): x.clamp_(lo,hi)
    x=x.detach(); out[init]=dict(steps=i,held=score(x,held),opt=score(x,opt),matched_noise=score(scr(x),held),pixel_r=[float(np.corrcoef(x[k].flatten(),C[k].flatten())[0,1]) for k in range(len(C))]); np.save(f"x_{src}_{init}.npy",x.numpy())
json.dump(out,open(f"tw_{src}.json","w"))
