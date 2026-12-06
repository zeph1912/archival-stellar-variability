"""Independent g-band cluster wild score diagnostics at the r-selected frequency.

Tests a local quadratic phase perturbation of a constant-frequency null, allowing
annual offsets and annual first/second harmonic shape. The frequency derivative
is projected out as a nuisance. Conditional on the template and block-noise model.
"""
from validate_timing import *
from scipy.stats import beta as betadist

def test(d,f0,days,trials=1000000,seed=61030):
    null=fitted(d,f0,0,flex=2,drift=False);t,y,e=arr(d);f=null['f'];b=np.array(null['beta']);X=matrix(t,f,0,8,2);w=1/np.sqrt(e*e+FLOOR**2);res=y-X@b
    Dq=(matrix(t,f,1e-6,8,2)-matrix(t,f,-1e-6,8,2))@b/2e-6
    Df=(matrix(t,f+1e-8,0,8,2)-matrix(t,f-1e-8,0,8,2))@b/2e-8
    A=np.column_stack([X,Df])*w[:,None];v=Dq*w;v-=A@np.linalg.lstsq(A,v,rcond=None)[0]
    labels=np.floor((t-58000)/days).astype(int);un=np.unique(labels);scores=np.array([np.sum(v[labels==k]*res[labels==k]*w[labels==k]) for k in un]);obs=abs(np.sum(scores));rng=np.random.default_rng(seed);exceed=0
    for start in range(0,trials,10000):
        signs=rng.integers(0,2,size=(min(10000,trials-start),len(scores)),dtype=np.int8)*2-1
        exceed+=int(np.sum(abs(signs@scores)>=obs))
    p=(exceed+1)/(trials+1);upper=float(betadist.ppf(.95,exceed+1,trials-exceed)) if exceed<trials else 1.
    return {'block_days':days,'blocks':len(un),'observed_score':float(obs),'exceedances':exceed,'trials':trials,'p':p,'p_upper95':upper,'family_allowance':2340,'adjusted_p':min(1,2340*p),'adjusted_upper95':min(1,2340*upper),
      'assumptions':'independent sign-symmetric errors between specified time blocks; fitted null and template conditioning; 130 targets x 3 block scales x 6 inspected model/quality variants'}

if __name__=='__main__':
    oid=624216100003308;d=pd.read_csv(ROOT/f'results/{oid}_g_barycentric.csv');allfits=json.loads((ROOT/'results/final_timing_fits.json').read_text());r=next(x for x in allfits if x['objectid']==oid);f0=r['models']['h8_flex2']['quadratic']['f'];out=[]
    for label,dd in [('default',d),('strict',clean(d,True))]:
        for days in [1,30,90]:
            z=test(dd,f0,days,seed=61030+days+(1000 if label=='strict' else 0));z['quality']=label;out.append(z);(ROOT/'results/3308_g_score_validation.json').write_text(json.dumps(out,indent=2));print(label,z,flush=True)
