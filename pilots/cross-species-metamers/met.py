import sys,torch,time,numpy as np,torch.nn.functional as F
from fast import load,FastCore,FastConv
from skimage import data,color,transform
torch.set_num_threads(4)
def grab(im,y,x,h=240,w=320):
    im=color.rgb2gray(im) if im.ndim==3 else im/255.; return transform.resize(im[y:y+h,x:x+w],(60,80),anti_aliasing=True)
ims=[grab(data.camera(),40,120),grab(data.chelsea(),20,60),grab(data.coffee(),60,120),grab(data.astronaut(),0,100)]
R=torch.tensor(np.stack(ims),dtype=torch.float32); R=(R-R.mean((1,2),keepdim=True))/R.std((1,2),keepdim=True); lo,hi=-2.5,2.5; R=R.clamp(lo,hi)
CUT,ON,NF=30,26,6
def movie(x): return torch.cat([torch.zeros(len(x),1,ON,60,80),x[:,None,None].expand(-1,1,CUT+NF-ON,-1,-1)],2)
class Retina:
    def __init__(s,n,ncell=48):
        m=load(n); s.core=FastCore(m)
        ks=list(m.data_info["n_neurons_dict"]); perf=m.data_info["pretrained_performance"]; s.g={}
        half={"A":ks[:1] if n=="marmoset" else ks[:4],"B":ks[-1:] if n=="marmoset" else ks[4:]}
        if n=="marmoset": half={"A":[k for k in ks if k.startswith("20220208")],"B":[k for k in ks if k.startswith("20220301")]}
        g=torch.Generator().manual_seed(0)
        for h,kk in half.items():
            W=torch.cat([m.readout[k].features.reshape(-1,m.readout[k].outdims).T for k in kk]); b=torch.cat([m.readout[k].bias for k in kk]); p=torch.cat([perf[k].flatten() for k in kk])
            i=torch.where(p>0.65)[0]; i=i[torch.randperm(len(i),generator=g)[:ncell]]; s.g[h]=(W[i],b[i]); print(n,h,"cells",len(i),"from",len(kk),"recordings",flush=True)
        s.nl=m.readout.nonlinearity
    def __call__(s,x):
        c=s.core(movie(x)); H,W=c.shape[-2:]; c=c[...,(H-16)//2:(H-16)//2+16,(W-36)//2:(W-36)//2+36]
        return {h:s.nl(torch.einsum("ncthw,oc->nothw",c,w)+b[None,:,None,None,None]) for h,(w,b) in s.g.items()}
def err(r,b): # squared response error relative to swapping in a different photo
    sd=b.std((0,2,3,4),keepdim=True)+1e-3; d=lambda a,c:(((a-c)/sd)**2).mean((1,2,3,4)); ref=torch.stack([d(b,b.roll(i,0)) for i in range(1,len(b))]).mean(0); return d(r,b)/ref
if __name__=="__main__":
    src=sys.argv[1]; budget=float(sys.argv[2]); S=Retina(src)
    with torch.no_grad(): b=S(R)["A"]
    torch.manual_seed(0); x=(0.7*torch.randn_like(R)).clamp(lo,hi).requires_grad_(True); opt=torch.optim.Adam([x],lr=0.12); t=time.time(); i=0
    while time.time()-t<budget:
        for q in opt.param_groups: q["lr"]=0.12*max(0.1,1-(time.time()-t)/budget)
        opt.zero_grad(); l=err(S(x)["A"],b); l.sum().backward(); opt.step(); i+=1
        with torch.no_grad(): x.clamp_(lo,hi)
        if i%15==1: print(i,round(time.time()-t),l.detach().numpy().round(3),flush=True); np.savez(f"met_{src}.npz",x=x.detach().numpy(),R=R.numpy())
    np.savez(f"met_{src}.npz",x=x.detach().numpy(),R=R.numpy()); print("done",i,l.detach().numpy().round(3),flush=True)
