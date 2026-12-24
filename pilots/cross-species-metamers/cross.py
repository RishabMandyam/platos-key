import sys,json,torch,numpy as np
from met import Retina,R,err
from PIL import Image
X={k:torch.tensor(np.load(f"met_{k}.npz")["x"]) for k in ("marmoset","mouse")}
def scr(x,seed=0): # noise with the same spectrum as the pixel difference: same size of change, not tuned to either species
    g=np.random.default_rng(seed); d=(x-R).numpy(); f=np.fft.fft2(d); p=np.angle(np.fft.fft2(g.standard_normal(d.shape)))
    n=np.real(np.fft.ifft2(np.abs(f)*np.exp(1j*p))); n*=d.std((1,2),keepdims=True)/n.std((1,2),keepdims=True); return (R+torch.tensor(n,dtype=torch.float32)).clamp(-2.5,2.5)
c=np.s_[:,15:45,20:60]
out={}
s=sys.argv[1]; S=Retina(s)
with torch.no_grad():
    b=S(R)
    for k,x in X.items():
        r=S(x); q=S(scr(x)); out[k]={h:dict(met=err(r[h],b[h]).tolist(),matched_noise=err(q[h],b[h]).tolist()) for h in "AB"}
        out[k]["pixel_r_center"]=[float(np.corrcoef(R.numpy()[c][i].ravel(),x.numpy()[c][i].ravel())[0,1]) for i in range(len(R))]
json.dump(out,open(f"cross_{s}.json","w"))
print("VIEWER",s)
for k in out:
    for h in "AB": print(f"  pair made for {k:9s} viewer cells {h}: metamer",np.round(out[k][h]["met"],3),"| same-size noise",np.round(out[k][h]["matched_noise"],3))
    print("   centre pixel r",np.round(out[k]["pixel_r_center"],2))
