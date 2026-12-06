"""Evaluate saved clocks on untouched sectors, propagating prediction covariance."""
from tess_validation_v6 import *

def points(sectors,rad,label,which):
    out=[]
    for s in sectors:
        ps=next(a for a in s['apertures'] if a['radius']==rad)['models'][label]
        if which=='common':
            a,b=ps;p={'epoch_bmjd_tdb':(a['epoch_bmjd_tdb']+b['epoch_bmjd_tdb'])/2,'shift_cycles':(a['shift_cycles']+b['shift_cycles'])/2,
                     'phase_errors':{k:(a['phase_errors'][k]+b['phase_errors'][k])/2 for k in a['phase_errors']},'boundary':a['boundary'] or b['boundary']}
        else:p=ps[0 if which=='primary' else 1]
        out.append(dict(p,sector=s['sector']))
    return out

def assess(frozen,measurements):
    ans=[]
    for m in frozen['timing_models']:
        for which in ['primary','secondary','common']:
            p=points(measurements['sectors'],m['radius'],m['model'],which)
            t=np.array([z['epoch_bmjd_tdb'] for z in p]);y=np.array([z['shift_cycles'] for z in p]);e=np.array([max(z['phase_errors'].values()) for z in p])
            x=(t-T0)/1000;X=np.c_[np.ones(len(t)),x,x*x];res={}
            for name,n in [('linear',2),('quadratic',3)]:
                fit=m[which][name];A=X[:,:n];beta=np.array(fit['beta']);cov=np.array(fit['covariance']);pred=A@beta
                V=np.diag(e*e)+A@cov@A.T;d=y-pred;cc=float(d@np.linalg.solve(V,d))
                res[name]={'predicted_phase':pred.tolist(),'observed_phase':y.tolist(),'residual_cycles':d.tolist(),'prediction_plus_measurement_covariance':V.tolist(),'chi':cc,'dof':len(t),'p_conditional':float(chi2.sf(cc,len(t)))}
            ans.append({'radius':m['radius'],'model':m['model'],'eclipse':which,'points':p,'prediction':res})
    return ans

if __name__=='__main__':
    frozen=json.loads((ROOT/'results/v6_gsc_prediction_frozen.json').read_text());measured=next(r for r in json.loads((ROOT/'results/v6_tess_local_validation.json').read_text()) if r['oid']==frozen['oid'])
    out={'oid':frozen['oid'],'fref':frozen['fref'],'fit_parameters_updated_using_reserved_data':False,'tests':assess(frozen,measured)}
    (ROOT/'results/v6_gsc_reserved_validation.json').write_text(json.dumps(out,indent=2))
    for r in out['tests']:
        if r['radius']==1.5 and r['model']=='main':print(r['eclipse'],{k:(v['chi'],v['p_conditional']) for k,v in r['prediction'].items()},flush=True)
