import scipy.io,numpy as np,torch,time,sys,ssl,certifi,os
os.environ["SSL_CERT_FILE"]=certifi.where(); torch.set_num_threads(3)
t=time.time(); d=scipy.io.loadmat("im.mat"); k=[x for x in d if x[0]!="_"]; v=d[k[0]]; print(k,v.shape,v.dtype,getattr(v.flat[0],"shape",None),round(time.time()-t),"s",flush=True)
import torch.nn.functional as F
X=torch.stack([F.interpolate(torch.tensor(np.ascontiguousarray(im)).permute(2,0,1)[None].float()/255,size=(224,224),mode="bilinear",antialias=True)[0] for im in v.ravel()])
X=(X-torch.tensor([.485,.456,.406])[None,:,None,None])/torch.tensor([.229,.224,.225])[None,:,None,None]; print(X.shape,round(time.time()-t),"s",flush=True)
dev="mps" if torch.backends.mps.is_available() else "cpu"
n=sys.argv[1]
if n=="dino": m=torch.hub.load("facebookresearch/dinov2","dinov2_vits14",verbose=False,trust_repo=True)
else:
    import torchvision.models as M; m=M.resnet50(weights="IMAGENET1K_V2"); m.fc=torch.nn.Identity()
m=m.eval().to(dev); out=[]
with torch.no_grad():
    for i in range(0,len(X),32): out.append(m(X[i:i+32].to(dev)).cpu())
E=torch.cat(out).numpy(); np.save(f"emb_{n}.npy",E); print(n,E.shape,round(time.time()-t),"s")
