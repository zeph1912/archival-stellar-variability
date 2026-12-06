"""Joint ZTF quadratic score with the same wild sign for shared time blocks.

Conditional diagnostic only; not calibrated for the complete adaptive search.
Separate null frequencies and yearly light-curve evolution are nuisance terms.
"""
from phase_models_v6 import *
from scipy.stats import beta as betadist
if __name__=='__main__':
    j=json.loads((ROOT/'results/v7_nsvs_ztf_replication.json').read_text());all_scores=[];all_times=[]
    for st in j['streams']:
        d=pd.read_csv(ROOT/f'results/v7_nsvs_{st["oid"]}_barycentric.csv');t,y,e=arr(d);m=st['independent_models']['1'];f=m['f'];X=design3(t,f,0,0);w=1/np.sqrt(e*e+FLOOR**2);b=np.linalg.lstsq(X*w[:,None],y*w,rcond=None)[0];res=(y-X@b)*w
        dq=(design3(t,f,1e-6,0)-design3(t,f,-1e-6,0))@b/2e-6;df=(design3(t,f+1e-8,0,0)-design3(t,f-1e-8,0,0))@b/2e-8;A=np.c_[X,df]*w[:,None];v=dq*w;v-=A@np.linalg.lstsq(A,v,rcond=None)[0];all_scores.append(v*res);all_times.append(t)
    scores=np.concatenate(all_scores);t=np.concatenate(all_times);out=[];N=1000000
    for days in [1,30,90]:
        labels=np.floor((t-58000)/days).astype(int);ss=np.array([np.sum(scores[labels==k]) for k in np.unique(labels)]);obs=abs(np.sum(ss));rng=np.random.default_rng(20261031+days);ex=0
        for start in range(0,N,10000):
            signs=rng.integers(0,2,size=(10000,len(ss)),dtype=np.int8)*2-1;ex+=int(np.sum(abs(signs@ss)>=obs))
        row={'block_days':days,'blocks':len(ss),'trials':N,'exceedances':ex,'p':(ex+1)/(N+1),'upper95':float(betadist.ppf(.95,ex+1,N-ex)),'scope':'Shared block signs across four streams; conditional on fitted templates and independent sign-symmetric block errors, not a global search false-alarm probability.'};out.append(row);print(row,flush=True)
    (ROOT/'results/v7_nsvs_joint_ztf_score.json').write_text(json.dumps(out,indent=2))
