import pickle,warnings,numpy as np,torch,io,contextlib; warnings.filterwarnings("ignore")
from scipy.stats import spearmanr,rankdata
from openretina.models.core_readout import load_core_readout_model as L
from openretina.utils.h5_handling import load_h5_into_dict
from openretina.data_io.hoefling_2024.responses import make_final_responses as mk, filter_responses as fr
raw=load_h5_into_dict("sub.h5"); r=mk(fr(raw,filter_cell_types=True,cell_types_list=list(range(1,33)),chirp_qi=.35,d_qi=.6,qi_logic="or",filter_counts=False,classifier_confidence=.25),response_type="natural")
N=("cnn","cnn_old","gru","lnp"); M={n:L(n+".ckpt","cpu").eval() for n in N}
te=torch.as_tensor(pickle.load(open("rgc_natstim_18x16_joint_normalized_2024-01-11.pkl","rb"))["test"]).float()
Z=lambda a:(a-a.mean(0))/(a.std(0)+1e-6); rng=np.random.default_rng(0)
for k,v in r.items():
    y=v.test if v.test is not None else (v.test_dict if getattr(v,"test_dict",None) else v.test_response); print("  test type",type(y).__name__, {a:np.shape(b) for a,b in y.items()} if isinstance(y,dict) else np.shape(y)); y=next(iter(y.values())) if isinstance(y,dict) else y; y=np.asarray(y).T; y=y if y.shape[0]==750 else y.T; nn=M["cnn"].data_info["n_neurons_dict"].get(k); print(k,"recorded test",y.shape,"model cells",nn)
    if nn!=y.shape[1]: print("  cell count mismatch, skipping"); continue
    p={}
    for n in N:
        with torch.no_grad(): p[n]=M[n](te[None],data_key=k)[0].numpy()
    y=y[-len(p["cnn"]):]; c={n:np.array([np.corrcoef(p[n][:,i],y[:,i])[0,1] for i in range(nn)]) for n in N}
    print("  my test corr",{n:round(float(np.nanmean(c[n])),2) for n in N},"| shipped",{n:round(float(M[n].data_info["pretrained_performance"][k].mean()),2) for n in N})
    good=np.where(np.min([c[n] for n in N[:3]],0)>.4)[0]; q=np.stack([Z(p[n][:,good]) for n in N[:3]]); yz=Z(y[:,good]); mu=q.mean(0); dis=q.std(0); err=(mu-yz)**2
    # block averages of 15 frames (0.5 s) so slow signals are not counted as many independent samples
    B=lambda a:a[:len(a)//15*15].reshape(-1,15,a.shape[1]).mean(1); d,e,m=B(dis),B(err),B(np.abs(mu))
    def part(a,b,z): a,b,z=map(rankdata,(a,b,z)); Q=np.c_[np.ones(len(z)),z,z**2]; f=lambda t:t-Q@np.linalg.lstsq(Q,t,rcond=None)[0]; return np.corrcoef(f(a),f(b))[0,1]
    raw_=np.array([spearmanr(d[:,i],e[:,i])[0] for i in range(len(good))]); par=np.array([part(d[:,i],e[:,i],m[:,i]) for i in range(len(good))])
    # null: circular time shift of the whole disagreement trace, same shift for all cells
    null=[np.mean([part(np.roll(d[:,i],s),e[:,i],m[:,i]) for i in range(len(good))]) for s in range(4,len(d)-4)]
    print(f"  {len(good)} good cells, {len(d)} blocks: disagreement vs real error rho {raw_.mean():.3f}; after controlling response size {par.mean():.3f}; time-shift null {np.mean(null):.3f} +/- {np.std(null):.3f}, max {np.max(null):.3f}")
    t=np.quantile(d,[.25,.75],axis=0); print("  mean squared error, lowest vs highest quarter of disagreement:",round(float(e[d<=t[0]].mean()),2),round(float(e[d>=t[1]].mean()),2))
