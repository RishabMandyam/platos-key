import sys,time,json,torch,numpy as np
import met; from met import Retina,R
torch.set_num_threads(4)
me,ot=sys.argv[1:3]; budget=float(sys.argv[3]); idx=[0,2]
def dist(r,b,ref): sd=ref["sd"]; return (((r-b)/sd)**2).mean((1,2,3,4))/ref["d"]
M,O=Retina(me),Retina(ot); refs={}
with torch.no_grad():
    for n,S in ((me,M),(ot,O)):
        b=S(R); refs[n]={h:(v[idx],dict(sd=v.std((0,2,3,4),keepdim=True)+1e-3)) for h,v in b.items()}
        for h,v in b.items():
            sd=refs[n][h][1]["sd"]; refs[n][h][1]["d"]=torch.stack([(((v-v.roll(i,0))/sd)**2).mean((1,2,3,4)) for i in range(1,len(v))]).mean(0)[idx]
x=torch.tensor(np.load(f"met_{me}.npz")["x"][idx]).clone().requires_grad_(True)
e=lambda n,S,x:{h:dist(v,*refs[n][h]) for h,v in S(x).items()}
with torch.no_grad(): s0={n:{h:v.tolist() for h,v in e(n,S,x).items()} for n,S in ((me,M),(ot,O))}
opt=torch.optim.Adam([x],lr=0.05); t=time.time(); i=0
while time.time()-t<budget:
    opt.zero_grad(); a=e(me,M,x)["A"]; o=e(ot,O,x)["A"]; l=60*torch.relu(a-0.03)-torch.log(o); l.sum().backward(); opt.step(); i+=1
    with torch.no_grad(): x.clamp_(-2.5,2.5)
    if i%6==1: print(i,round(time.time()-t),"self",a.detach().numpy().round(3),"other",o.detach().numpy().round(3),flush=True)
with torch.no_grad(): s1={n:{h:v.tolist() for h,v in e(n,S,x).items()} for n,S in ((me,M),(ot,O))}
np.savez(f"con_{me}.npz",x=x.detach().numpy(),R=R[idx].numpy()); json.dump(dict(start=s0,end=s1,steps=i),open(f"con_{me}.json","w"))
print("steps",i); [print(k,n,h,np.round(v,3)) for k,s in (("start",s0),("end",s1)) for n in s for h,v in s[n].items()]
