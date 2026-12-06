"""Free TESS clocks and genuinely unused-sector prediction assessment.

No parameter is refitted to the holdout. Prediction uncertainty is propagated
as a full covariance, retaining its cross-sector correlation.
"""
from pathlib import Path
import json
import numpy as np
from scipy.stats import chi2
ROOT=Path(__file__).resolve().parents[1]
T0=59580.

def main():
    rows=json.loads((ROOT/'results/tess_phase_prediction.json').read_text())
    frozen=json.loads((ROOT/'results/frozen_tess_holdout.json').read_text())
    allfits=[]
    for row in rows:
        for rad in [1,1.5,2]:
            a=[next(x for x in s['apertures'] if x['radius']==rad) for s in row['sectors']]
            t=np.array([x['mean_bmjd_tdb'] for x in a]);y=np.array([x['phase'] for x in a]);e=np.array([max(x['phase_errors'].values()) for x in a]);x=(t-T0)/1000
            X=np.c_[np.ones(len(t)),x,x*x];fits={}
            for label,n in [('linear',2),('quadratic',3)]:
                A=X[:,:n]/e[:,None];b=np.linalg.lstsq(A,y/e,rcond=None)[0];cov=np.linalg.inv(A.T@A);c=float(np.sum(((y-X[:,:n]@b)/e)**2))
                fits[label]={'beta':b.tolist(),'covariance':cov.tolist(),'chi':c,'dof':len(t)-n}
            q=fits['quadratic']['beta'][2];se=np.sqrt(fits['quadratic']['covariance'][2][2]);scale=-2/row['ztf_quadratic']['f']**2/1e6*365.25*86400
            result={'oid':row['oid'],'radius':rad,'sector_numbers':[s['sector'] for s in row['sectors']],'fits':fits,'pdot_equivalent_s_year':q*scale,'pdot_equivalent_se_s_year':abs(scale)*se,'delta_chi':fits['linear']['chi']-fits['quadratic']['chi']}
            result['p_conditional']=float(chi2.sf(max(0,result['delta_chi']),1));allfits.append(result)
            if row['oid']==frozen['oid'] and rad==1.5:
                # The sector split predates retrieval. A later documented,
                # deterministic archive time-standard fix requires recomputing
                # model coefficients using only those same discovery sectors.
                di=[i for i,s in enumerate(row['sectors']) if s['sector'] in frozen['discovery_sectors']]
                fixed_models={}
                for label,n in [('linear',2),('quadratic',3)]:
                    A=X[di,:n]/e[di,None];b=np.linalg.lstsq(A,y[di]/e[di],rcond=None)[0];cov=np.linalg.inv(A.T@A)
                    fixed_models[label]={'beta':b.tolist(),'covariance':cov.tolist()}
                ix=[i for i,s in enumerate(row['sectors']) if s['sector'] in frozen['held_out_sectors']];hX=X[ix];hy=y[ix];he=e[ix];tests={}
                for label,n in [('linear',2),('quadratic',3)]:
                    b=np.array(fixed_models[label]['beta']);cov=np.array(fixed_models[label]['covariance']);pred=hX[:,:n]@b;V=np.diag(he*he)+hX[:,:n]@cov@hX[:,:n].T;res=hy-pred
                    c=float(res@np.linalg.solve(V,res));sign,ld=np.linalg.slogdet(V);assert sign==1
                    tests[label]={'chi':c,'dof':len(ix),'p_conditional':float(chi2.sf(c,len(ix))),'predicted_phase':pred.tolist(),'residual_cycles':res.tolist(),'predictive_covariance':V.tolist(),'minus2_log_predictive_likelihood':float(c+ld+len(ix)*np.log(2*np.pi))}
                h={'oid':row['oid'],'sectors':[row['sectors'][i]['sector'] for i in ix],'observed_phase':hy.tolist(),'phase_se':he.tolist(),'epoch_bmjd_tdb':t[ix].tolist(),'frozen_file':'results/frozen_tess_holdout.json','corrected_discovery_models':fixed_models,'tests':tests,'scope':'Sector split frozen before retrieval; deterministic CCD-centre to target time correction applied after initial holdout inspection, refitting only the original discovery sectors. Conditional predictive check includes discovery-fit covariance, but not unmodelled sector systematics. This is not a fully untouched end-to-end pipeline test.'}
                (ROOT/'results/fresh_tess_holdout_validation.json').write_text(json.dumps(h,indent=2));print('HOLDOUT',json.dumps(h),flush=True)
    (ROOT/'results/free_tess_clock_validation.json').write_text(json.dumps(allfits,indent=2))
    for r in allfits:print('FREE',r['oid'],r['radius'],r['pdot_equivalent_s_year'],r['pdot_equivalent_se_s_year'],r['fits']['linear']['chi'],r['fits']['quadratic']['chi'])

if __name__=='__main__':main()
