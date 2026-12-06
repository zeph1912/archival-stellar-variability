"""Reconstructed v9 estimators, 2026-11-05."""
from pathlib import Path
import json,numpy as np,pandas as pd
from scipy.stats import beta
ROOT=Path(__file__).resolve().parents[1]
ROWS=json.loads((ROOT/'target_record.json').read_text())['rows']
if (ROOT/'reserve_plan_frozen.json').exists():ROWS+=json.loads((ROOT/'reserve_plan_frozen.json').read_text())['rows']
T0=59580.
def phase(t,row):return np.mod(row['f']*(np.asarray(t)-T0)+row['q']*((np.asarray(t)-T0)/1000)**2,1)
def year(t):return (np.floor((np.asarray(t)-58119)/365.25)+2018).astype(int)
def harmonics(ph,h=8):return np.column_stack([v for k in range(1,h+1) for v in (np.sin(2*np.pi*k*ph),np.cos(2*np.pi*k*ph))])
def basis(ph,lab,ny,h=8,flex=4):
 H=harmonics(ph,h);one=np.eye(ny)[lab]
 return np.column_stack([one,H[:,2*flex:]]+[H[:,:2*flex]*one[:,j,None] for j in range(ny)])
def wls(X,y,e,t,kind='ztf',blocks=(1,7)):
 w=1/np.sqrt(e*e+.015**2) if kind=='ztf' else 1/np.maximum(e,np.median(e)*.25)
 for it in range(4):
  A=X*w[:,None];b=np.linalg.lstsq(A,y*w,rcond=1e-11)[0];res=y-X@b
  if it<3:
   sig=max(.015 if kind=='ztf' else np.median(e),1.4826*np.median(abs(res-np.median(res))))
   w=1/np.sqrt(e*e+(.015**2 if kind=='ztf' else sig**2))*np.sqrt(5/(4+(res/sig)**2))
 A=X*w[:,None];inv=np.linalg.pinv(A.T@A,rcond=1e-11);rank=np.linalg.matrix_rank(A)
 covs={};counts={}
 for days in blocks:
  lab=np.floor((t-t.min())/days).astype(int);un=np.unique(lab)
  scores=np.array([np.sum(A[lab==j]*(res[lab==j]*w[lab==j])[:,None],axis=0) for j in un])
  covs[str(days)]=inv@scores.T@scores@inv*len(un)/max(1,len(un)-1)*len(t)/max(1,len(t)-rank)
  counts[str(days)]=len(un)
 return dict(b=b,res=res,w=w,inv=inv,covs=covs,blocks=counts,rank=rank,X=X,y=y,e=e,t=t)
def contrast(fit,c):
 d=float(c@fit['b']);ses={k:float(np.sqrt(max(0,c@v@c))) for k,v in fit['covs'].items()};se=max(ses.values())
 return dict(delta=d,se=se,z=d/se,errors=ses)
def restricted_bootstrap(fit,c,seed,draws=300000,blocks=(1,7)):
 X,y,t,w,inv,b=(fit[k] for k in ['X','y','t','w','inv','b'])
 obs=float(c@b);b0=b-inv@c*(obs/(c@inv@c));lev=np.sum((X@inv)*X,axis=1)*w*w
 nullres=(y-X@b0)/np.sqrt(np.maximum(.1,1-lev));lin=(c@inv@X.T)*w*w
 rng=np.random.default_rng(seed);out={}
 for days in blocks:
  lab=np.floor((t-t.min())/days).astype(int);un=np.unique(lab);s=np.array([np.sum(lin[lab==j]*nullres[lab==j]) for j in un]);k=0
  for start in range(0,draws,5000):
   n=min(5000,draws-start);sign=rng.choice([-1.,1.],size=(n,len(s)));k+=int(np.sum(sign@s>=obs))
  out[str(days)]=dict(exceed=k,draws=draws,clusters=len(un),p=(k+1)/(draws+1),p95_upper=float(beta.ppf(.95,k+1,draws-k)) if k<draws else 1.)
 return dict(observed=obs,blocks=out,p95_upper=max(v['p95_upper'] for v in out.values()))
def save_json(path,obj):
 def enc(v):
  if isinstance(v,np.ndarray):return v.tolist()
  if isinstance(v,np.generic):return v.item()
  raise TypeError(type(v).__name__)
 path.write_text(json.dumps(obj,indent=2,default=enc,allow_nan=False))
