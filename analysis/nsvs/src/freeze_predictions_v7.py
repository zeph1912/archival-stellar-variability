"""Freeze validation clocks and uncertainty before requesting reserved TESS flux."""
from phase_models_v6 import *
from tess_local_eclipses import timing_fit
from datetime import datetime,timezone
def groups(r,rad,label):
    gs=[[next(a for a in ss['apertures'] if a['radius']==rad)['models'][label][k] for ss in r['sectors']] for k in [0,1]]
    common=[{'epoch_bmjd_tdb':(a['epoch_bmjd_tdb']+b['epoch_bmjd_tdb'])/2,'shift_cycles':(a['shift_cycles']+b['shift_cycles'])/2,'phase_errors':{k:(a['phase_errors'][k]+b['phase_errors'][k])/2 for k in a['phase_errors']}} for a,b in zip(*gs)]
    return dict(primary=gs[0],secondary=gs[1],common=common)
def phase_covariance(d,m):
    t,y,e=arr(d);f,q,c=m['f'],m['q'],m['c'];h,flex=m['h'],m['flex'];X=design3(t,f,q,c,h,flex);w=1/np.sqrt(e*e+FLOOR**2);b=np.linalg.lstsq(X*w[:,None],y*w,rcond=None)[0];res=(y-X@b)*w
    deriv=[(design3(t,f+1e-8,q,c,h,flex)-design3(t,f-1e-8,q,c,h,flex))@b/2e-8/3000]
    if m['degree']>=2:deriv.append((design3(t,f,q+1e-6,c,h,flex)-design3(t,f,q-1e-6,c,h,flex))@b/2e-6)
    if m['degree']>=3:deriv.append((design3(t,f,q,c+1e-6,h,flex)-design3(t,f,q,c-1e-6,h,flex))@b/2e-6)
    A=X*w[:,None];D=np.column_stack(deriv)*w[:,None];D-=A@np.linalg.lstsq(A,D,rcond=None)[0];inv=np.linalg.inv(D.T@D);out={}
    for days in [1,30,90]:
        lab=np.floor((t-58000)/days).astype(int);scores=np.array([np.sum(D[lab==k]*res[lab==k,None],axis=0) for k in np.unique(lab)]);g=len(scores)
        cov=inv@(scores.T@scores)@inv*g/(g-1)*len(t)/(len(t)-A.shape[1]-D.shape[1]);out[str(days)]=cov.tolist()
    return out
if __name__=='__main__':
    dest=ROOT/'results/v7_prediction_frozen.json';assert not dest.exists(),'Never overwrite frozen predictions'
    rr=json.loads((ROOT/'results/v7_tess_discovery.json').read_text());out={'created_utc':datetime.now(timezone.utc).isoformat(),'targets':[]}
    configs=[(1,'main'),(1.5,'main'),(2,'main')]+[(1.5,x) for x in ['order4','order8','narrow','wide','no_slope']]
    for r in rr:
        oid=r['oid'];oo={'oid':oid,'fref':r['fref'],'configurations':[]}
        if oid==610215300000339:
            for rad,label in configs:
                g=groups(r,rad,label);oo['configurations'].append({'radius':rad,'model':label,'fits':{k:timing_fit(v,r['fref']) for k,v in g.items()}})
            oo['prediction']='For each fit, shift = beta[0]+beta[1]*(t-59580)/1000+[beta[2]*((t-59580)/1000)^2]. Propagate full beta covariance and validation measurement error.'
        else:
            old=next(x for x in json.loads((ROOT/'results/v6_phase_models.json').read_text()) if x['objectid']==oid)
            models=old['bands']['r']['models'];d=pd.read_csv(ROOT/f'results/{oid}_r_barycentric.csv')
            oo['r_models']={k:dict(m,covariance_scaled_f_q_c=phase_covariance(d,m)) for k,m in models.items()}
            for rad,label in configs:oo['configurations'].append({'radius':rad,'model':label,'anchors':{k:v[0] for k,v in groups(r,rad,label).items()}})
            oo['prediction']='shift(t)=anchor.shift - (f_model-fref)*(t-anchor.epoch) - q*(((t-59580)/1000)^2-((anchor.epoch-59580)/1000)^2) - c*(((t-59580)/1000)^3-((anchor.epoch-59580)/1000)^3). Covariance coordinates are (3000*f,q,c); max block variance over 1/30/90 days, plus anchor and reserved TESS cluster errors.'
        out['targets'].append(oo)
    dest.write_text(json.dumps(out,indent=2));print(out['created_utc'],[r['oid'] for r in out['targets']],flush=True)
