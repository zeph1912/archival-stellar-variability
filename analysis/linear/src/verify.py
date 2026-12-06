"""Verify input counts, timing models, gradients, uncertainties and figure data."""
from analyze import *

def main():
    summary=json.loads((OUT/'timing_analysis.json').read_text());best=summary['joint']['h8_annual2']['quadratic'];val=json.loads((OUT/'validation.json').read_text());raw=pd.read_csv(ROOT/'raw/ztf_cone.csv');total=0
    for band in ['r','g','i']:
        d=pd.read_csv(OUT/f'ztf_{band}_barycentric.csv');fresh=convert(clean(raw[raw.oid==IDS[band]]));assert len(d)==len(fresh)==summary['bands'][band]['count'];np.testing.assert_allclose(d.bmjd_tdb,fresh.bmjd_tdb,atol=1e-8,rtol=0)
        if band=='i':continue
        t,y,e=arrays(d);X,D=design(t,best['f'],best['q'],derivs=True);chi,b,r=regression(X,y,e);stored=pd.read_csv(OUT/f'{band}_joint_fit.csv');np.testing.assert_allclose(stored.model_mag+stored.residual,y,atol=1e-10);np.testing.assert_allclose(stored.residual,r,atol=1e-7);total+=chi
        # Test the variable-projection gradient away from the optimum.
        f=best['f']+FSCALE*.01;q=best['q']+.002;X,D=design(t,f,q,derivs=True);_,b,r=regression(X,y,e);analytic=np.array([-2*np.sum(r*(v@b)/e**2) for v in D]);fd=[]
        for k in range(2):
            h=1e-5;dp=[FSCALE*h,0] if k==0 else [0,h];plus=regression(design(t,f+dp[0],q+dp[1]),y,e)[0];minus=regression(design(t,f-dp[0],q-dp[1]),y,e)[0];fd.append((plus-minus)/(2*h))
        np.testing.assert_allclose(analytic,fd,rtol=2e-4,atol=.02)
    np.testing.assert_allclose(total,best['chi'],rtol=1e-8)
    for days in [1,30]:
        b=pd.read_csv(OUT/f'bootstrap_{days}day.csv');assert len(b)==400 and b.success.all();np.testing.assert_allclose(np.quantile(b.pdot_s_year,[.025,.975]),val['bootstrap'][str(days)]['ci95'])
    assert all(v['fit']['pdot_s_year']<0 for v in val['leave_one_season_out'])
    seasonal=pd.read_csv(OUT/'seasonal_timing.csv');np.testing.assert_allclose(seasonal.oc_min,-seasonal.phase_shift/best['f']*1440)
    ext=json.loads((OUT/'external_checks.json').read_text());assert all(v['amplitude_scale']>0 for v in ext['tess'])
    for sec in [22,49]:
        d=pd.read_csv(OUT/f'tess_s{sec}_fit.csv');np.testing.assert_allclose(d.flux,d.model+d.residual,atol=1e-12)
    assert all(abs(v['quadratic_residual_sigma'])<2 for v in ext['comparisons'])
    audit=json.loads((ROOT/'catalogues/lohr2015_search.json').read_text());assert audit['distinct_identifiers']==836 and audit['within_60arcsec']==0
    print('Passed: public input counts and time conversion; fitted components; analytic gradient; bootstrap intervals; season checks; TESS arithmetic; catalogue scope.')

if __name__=='__main__':main()
