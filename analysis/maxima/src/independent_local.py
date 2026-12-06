"""Separate local quadratic fits, using an independent design and covariance calculation."""
from pathlib import Path
import json,numpy as np,pandas as pd
ROOT=Path(__file__).resolve().parents[1]
def local_check(frame,row,centres):
 t=frame.t.to_numpy();y=frame.mag.to_numpy();e=frame.magerr.to_numpy()
 year=(np.floor((t-58119)/365.25)+2018).astype(int)
 ph=np.mod(row['f']*(t-59580)+row['q']*((t-59580)/1000)**2,1)
 offsets=(ph[:,None]-np.array(centres)[None,:]+.5)%1-.5
 peak=np.argmin(abs(offsets),axis=1);x=offsets[np.arange(len(t)),peak]
 keep=(abs(x)<.1)&np.isin(year,[row['year_low'],row['year_high']])
 t,y,e,year,peak,x=[a[keep] for a in [t,y,e,year,peak,x]]
 cell=(year==row['year_high']).astype(int)*2+peak
 indicators=(cell[:,None]==np.arange(4)).astype(float);x=x/.1
 X=np.column_stack([indicators,indicators*x[:,None],indicators*x[:,None]**2]+[(t-t[year==yr].mean())/365.25*(year==yr) for yr in [row['year_low'],row['year_high']]])
 w=1/np.hypot(e,.015)
 for step in range(4):
  A=X*w[:,None];b=np.linalg.lstsq(A,y*w,rcond=1e-11)[0];res=y-X@b
  if step<3:
   s=max(.015,1.4826*np.median(abs(res-np.median(res))))
   w=np.sqrt(5/(4+(res/s)**2))/np.hypot(e,.015)
 c=np.r_[-1.,1.,1.,-1.,np.zeros(X.shape[1]-4)];v=c@np.linalg.pinv(A.T@A,rcond=1e-11)
 errors={}
 for days in [1,7]:
  labels=np.floor((t-t.min())/days).astype(int);groups=np.unique(labels)
  scores=np.array([np.sum(A[labels==g]*(res[labels==g]*w[labels==g])[:,None],axis=0) for g in groups])
  error=np.sqrt(np.sum((scores@v)**2)*len(groups)/(len(groups)-1)*len(t)/(len(t)-np.linalg.matrix_rank(A)))
  errors[str(days)]=float(error)
 delta=float(c@b);se=max(errors.values())
 return dict(delta=delta,se=se,z=delta/se,counts=np.bincount(cell,minlength=4).tolist(),cluster_errors=errors)
def main():
 rows=json.loads((ROOT/'target_record.json').read_text())['rows']+json.loads((ROOT/'reserve_plan_frozen.json').read_text())['rows']
 selection=json.loads((ROOT/'results/final_selection.json').read_text())
 preferred={r['oid'] for r in selection['rows'] if r['status']=='preferred_observational_candidate'}
 out=[]
 for row in rows:
  z=json.loads((ROOT/f'results/{row["oid"]}_ztf.json').read_text());centres=z['centre_reconstruction']['centres']
  r={'oid':row['oid'],'preferred':row['oid'] in preferred,'bands':{}}
  for band in ['g','r']:
   d=pd.read_csv(ROOT/f'results/{row["oid"]}_{band}_quality.csv');r['bands'][band]=local_check(d,row,centres)
  out.append(r)
 good=[v for r in out if r['preferred'] for v in r['bands'].values()]
 assert len(good)==24 and all(v['delta']>0 for v in good)
 result={'rows':out,'preferred_sources':12,'same_direction_both_bands':12,'minimum_preferred_z':min(v['z'] for v in good)}
 (ROOT/'results/independent_local.json').write_text(json.dumps(result,indent=2))
 print({k:v for k,v in result.items() if k!='rows'})
if __name__=='__main__':main()
