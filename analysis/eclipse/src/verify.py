"""Check the numerical evidence against the retained photometry and models."""
import json
import numpy as np
import pandas as pd
from astropy.table import Table
from analyze import ROOT,OUT,IDS,clean,T0,wave
from phase_tests import block_test

def close(a,b,atol=1e-9):
    np.testing.assert_allclose(a,b,rtol=1e-7,atol=atol)

def main():
    raw=pd.read_csv(ROOT/'raw/ztf_cone.csv');z=json.loads((OUT/'ztf_analysis.json').read_text())
    for band in ['r','g','i']:
        q=clean(raw[raw.oid==IDS[band]]);a=pd.read_csv(OUT/f'{band}_fit.csv');s=z[band]
        assert len(q)==len(a)==s['n']
        close(q.hjd.to_numpy()-2400000.5,a.hmjd)
        close(a.mag,a.primary_and_mean+a.secondary_model+a.residual)
        close(a.secondary_isolated,a.secondary_model+a.residual)
        close(np.sum((a.residual/a.error)**2),s['chi'])
        close((s['chi_null']-s['chi'])/s['chi_null'],s['gain'])
        close(a.secondary_phase,((a.hmjd-T0)*s['f2'])%1)
        close(a.secondary_model,wave(a.hmjd.to_numpy(),s['f2'],6)@np.array(s['coeff_secondary_mag']))
        assert 14.707<s['p2_h']<14.708
        if band in ['r','g']:
            assert all(x['delta_chi']>0 for x in s['aliases'])
            assert s['double_period']['bic']>s['bic']
    print('ZTF: raw measurement counts, phases, models, residuals, gains and aliases agree.')
    add=json.loads((OUT/'additional_checks.json').read_text())
    for band in ['r','g']:
        b=pd.read_csv(OUT/f'{band}_night_bootstrap.csv');s=add['bootstrap'][band]
        assert len(b)==s['count'] and int(b.converged.sum())==s['converged']
        close(np.quantile(b.p2_h,[.025,.975]),s['period_h_95'])
    print('Night bootstrap: archived intervals agree with the individual refits.')
    tt=json.loads((OUT/'tess_analysis.json').read_text());pt=json.loads((OUT/'phase_tests.json').read_text())
    for sec in [14,40,74]:
        a=pd.read_csv(OUT/f'tess_s{sec}_fit.csv');s=next(x for x in tt if x['sector']==sec and x['radius']==1.5 and x['spacing_days']==3)
        close(a.relative_flux,a.primary_and_trend+a.secondary_model+a.residual)
        close(a.secondary_isolated,a.secondary_model+a.residual)
        assert len(a)==s['n'] and s['normalization_raw_positive']>0
        assert 14.6<s['blind_BLS']['period']*24<14.8
        p=OUT/f'tess_s{sec}_test_input.npz';q=np.load(p)
        close(a.phase,((q['t']-T0)*float(q['frequency']))%1)
        assert all(x['fits']['equal']['template_scale']>0 and x['fits']['student_t']['template_scale']>0 for x in tt if x['sector']==sec)
        for d in [1,2]:
            s=next(x for x in pt if x['input']==p.name and x['block_days']==d)
            # A few seeded trials trigger the independent direct-fit score assertion.
            quick=block_test(p,d,12,430+sec+d)
            close(quick['observed_delta_weighted_ss'],s['observed_delta_weighted_ss'])
            close((s['exceedances']+1)/(s['trials']+1),s['p_mc'])
    print('TESS: positive normalization, residual arithmetic, blind periods and phase-test scores agree.')
    print('All ZTF and TESS numerical checks passed.')

if __name__=='__main__':main()
