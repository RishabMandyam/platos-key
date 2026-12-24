import torch,time,warnings; warnings.filterwarnings("ignore")
from openretina.models.core_readout import load_core_readout_from_remote
from openretina.modules.layers.convolutions import compute_temporal_kernel, STSeparableBatchConv3d
class FastConv:
    def __init__(s,c,tol=1e-3):
        with torch.no_grad():
            W=compute_temporal_kernel(c._log_speed_default,c.sin_weights,c.cos_weights,c.temporal_kernel_size,c.subsampling_factor)[...,0,0]
            o,i,T=W.shape; U,S,V=torch.linalg.svd(W.reshape(o*i,T),full_matrices=False); r=int((S>tol*S[0]).sum()); s.B=V[:r]; A=(U[:,:r]*S[:r]).reshape(o,i,r)
            s.K=(A[...,None,None]*c.weight_spatial.reshape(o,i,1,*c.weight_spatial.shape[-2:])).reshape(o,i*r,*c.weight_spatial.shape[-2:]); s.bias=c.bias; s.k=s.K.shape[-1]; s.T=T; s.r=r; s.cache={}
            assert c.padding in (0,(0,0,0),[0,0,0],"valid"),c.padding
    def __call__(s,x): # x: N,C,T,H,W -> valid correlation
        N,C,T,H,W=x.shape; y=x.unfold(2,s.T,1)@s.B.T if False else torch.einsum("nctkhw,rk->ncrthw",x.unfold(2,s.T,1).permute(0,1,2,5,3,4),s.B)
        T2=y.shape[3]; y=y.reshape(N,C*s.r,T2,H,W).transpose(1,2).reshape(N*T2,C*s.r,H,W)
        if (H,W) not in s.cache: s.cache[(H,W)]=torch.fft.rfft2(s.K,s=(H,W)).conj().permute(2,3,1,0).reshape(-1,C*s.r,s.K.shape[0])
        F=torch.fft.rfft2(y); f=F.shape[-1]; F=F.permute(2,3,0,1).reshape(-1,N*T2,C*s.r)
        O=torch.bmm(F,s.cache[(H,W)]).reshape(H,f,N*T2,-1).permute(2,3,0,1); z=torch.fft.irfft2(O,s=(H,W))[...,:H-s.k+1,:W-s.k+1]
        z=z.reshape(N,T2,-1,*z.shape[-2:]).transpose(1,2)
        return z if s.bias is None else z+s.bias[None,:,None,None,None]
class FastCore:
    def __init__(s,m):
        s.layers=[]
        for name,l in m.core.features.named_children():
            for n2,sub in l.named_children(): s.layers.append(FastConv(sub) if isinstance(sub,STSeparableBatchConv3d) else sub)
    def __call__(s,x):
        for l in s.layers: x=l(x)
        return x
def load(n):
    m=load_core_readout_from_remote("karamanlis_2024_"+n,"cpu").eval()
    for p in m.parameters(): p.requires_grad_(False)
    return m
if __name__=="__main__":
    import sys,inspect; torch.set_num_threads(3); n=sys.argv[1]; m=load(n); f=FastCore(m); cut=m.data_info["model_cut_frames"]
    print(n,"kernels",[(l.T,l.k,l.r) for l in f.layers if isinstance(l,FastConv)],"cut",cut,flush=True)
    s=sum(l.k-1 for l in f.layers if isinstance(l,FastConv))+3; x=torch.randn(1,1,cut+1,s,s)
    with torch.no_grad(): b=f(x); t=time.time(); a=m.core(x); print("orig small",round(time.time()-t,1),"s  max rel err",((a-b).abs().max()/a.abs().max()).item(),a.shape,flush=True)
    for N in (1,4):
        x=torch.randn(N,1,cut+8,60,80,requires_grad=True); f(x); t=time.time(); c=f(x); c.pow(2).sum().backward(); print("N",N,"fast fwd+back",round(time.time()-t,2),tuple(c.shape),flush=True)
    if n=="mouse": 
        from openretina.modules.readout import multi_readout as R; print(inspect.getsource(type(m.readout).forward)[:1600] if hasattr(type(m.readout),"forward") else "")
