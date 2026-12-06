"""Combine local timings and test their fixed, non-polynomial clock in ZTF.

The piecewise-linear interpolation is descriptive. It is specified entirely by
TESS eclipse measurements. ZTF only fits its band/field-specific light-curve
shape and annual nuisance terms; no timing parameters are fitted to it under
this alternative. This is a cross-survey diagnostic, not a fresh blind sample.
"""
from assess_predictions_v6 import *
from phase_models_v6 import model,arr,clean,regression

def phase_matrix(t,phase,h=8,flex=2):
    yr=np.floor((t-58119)/365.25).astype(int);levels=np.unique(yr);ph=2*np.pi*phase
    W=np.column_stack([z for k in range(1,h+1) for z in (np.sin(k*ph),np.cos(k*ph))])
    X=np.column_stack([*[yr==k for k in levels],W])
    if flex:X=np.column_stack([X,*[W[:,j]*(yr==k) for k in levels[1:] for j in range(2*flex)]])
    return X

def combined():
    oid=658204200002564
    discovery=next(r for r in json.loads((ROOT/'results/v6_tess_local_discovery.json').read_text()) if r['oid']==oid)
    validation=next(r for r in json.loads((ROOT/'results/v6_tess_local_validation.json').read_text()) if r['oid']==oid)
    extra=json.loads((ROOT/'results/v6_gsc_extra_timing.json').read_text())
    sectors=sorted(discovery['sectors']+validation['sectors']+extra['sectors'],key=lambda s:s['sector']);fits=[]
    for r in discovery['timing']:
        ans={'radius':r['radius'],'model':r['model']}
        for which in ['primary','secondary','common']:
            ps=points(sectors,r['radius'],r['model'],which);fit=timing_fit(ps,discovery['fref']);factor=1440/discovery['fref']
            fit['points']=ps;fit['oc_best_linear_minutes']=(np.array(fit['linear']['residual_cycles'])*factor).tolist()
            fit['oc_best_linear_range_minutes']=float(np.ptp(fit['oc_best_linear_minutes']));ans[which]=fit
        fits.append(ans)
    result={'oid':oid,'fref':discovery['fref'],'period_days':1/discovery['fref'],'sectors':sectors,'fits':fits,
       'time_standard':'Approximate target BJD_TDB minus 2400000.5; remaining spacecraft correction bounded by 1.5 s',
       'interpretation':'Common, non-parabolic eclipse timing variation; permanent period derivative and physical cause are not established.'}
    (ROOT/'results/v6_gsc_all_timings.json').write_text(json.dumps(result,indent=2));return result

def ztf_test(alltimes):
    main=next(x for x in alltimes['fits'] if x['radius']==1.5 and x['model']=='main')['common'];ps=main['points']
    tt=np.array([p['epoch_bmjd_tdb'] for p in ps]);dd=np.array([p['shift_cycles'] for p in ps]);f=alltimes['fref'];out=[]
    for oid,band in [(658204200002564,'r'),(657201100017914,'r'),(658104200001927,'g'),(657101100001644,'g')]:
        d=pd.read_csv(ROOT/f'results/{oid}_{band}_barycentric.csv');d=d[(d.bmjd_tdb>=tt.min())&(d.bmjd_tdb<=tt.max())]
        for label,h,flex,strict in [('main',8,2,False),('strict',8,2,True),('h4',4,1,False),('h12',12,2,False)]:
            dc=clean(d,True) if strict else d;t,y,e=arr(dc);null=model([(t,y,e)],f,1,h,flex)
            phase=f*(t-T0)-np.interp(t,tt,dd);X=phase_matrix(t,phase,h,flex);chi,beta=regression(X,y,e)
            out.append({'oid':oid,'band':band,'variant':label,'n':len(t),'linear_chi':null['chi'],'fixed_tess_clock_chi':chi,'gain':1-chi/null['chi'],
                        'null_frequency':null['f'],'tess_timing_parameters_refitted':False})
    (ROOT/'results/v6_gsc_ztf_clock_validation.json').write_text(json.dumps(out,indent=2));return out

if __name__=='__main__':
    alltimes=combined();main=next(x for x in alltimes['fits'] if x['radius']==1.5 and x['model']=='main')
    for which in ['primary','secondary','common']:
        m=main[which];print(which,'linear chi,dof',m['linear']['chi'],m['linear']['dof'],'quadratic',m['quadratic']['chi'],m['quadratic']['dof'],'range min',m['oc_best_linear_range_minutes'],flush=True)
    for r in ztf_test(alltimes):print(r,flush=True)
