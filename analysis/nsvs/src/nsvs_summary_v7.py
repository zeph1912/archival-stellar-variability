"""Four-sector timing measurements and a reserved-sector prediction test."""
from freeze_predictions_v7 import *
from scipy.optimize import linprog
OID=657201400015105
def combined():
    a=next(x for x in json.loads((ROOT/'results/v7_tess_discovery.json').read_text()) if x['oid']==OID)
    b=next(x for x in json.loads((ROOT/'results/v7_tess_validation.json').read_text()) if x['oid']==OID)
    return dict(a,sectors=sorted(a['sectors']+b['sectors'],key=lambda r:r['sector']))
if __name__=='__main__':
    r=combined();f=r['fref'];p=json.loads((ROOT/'results/v7_nsvs_prediction_frozen.json').read_text());configs=[];tests=[]
    val=next(x for x in json.loads((ROOT/'results/v7_tess_validation.json').read_text()) if x['oid']==OID)
    for conf in p['configurations']:
        rad,label=conf['radius'],conf['model'];gg=groups(r,rad,label);res={'radius':rad,'model':label,'eclipses':{}}
        for key,g in gg.items():
            fs=timing_fit(g,f);y=np.array([v['shift_cycles'] for v in g]);t=np.array([v['epoch_bmjd_tdb'] for v in g]);x=(t-T0)/1000;X=np.c_[np.ones(len(t)),x]
            lp=linprog([0,0,1],A_ub=np.r_[np.c_[X,-np.ones(len(t))],np.c_[-X,-np.ones(len(t))]],b_ub=np.r_[y,-y],bounds=[(None,None),(None,None),(0,None)],method='highs');assert lp.success
            res['eclipses'][key]={'points':g,'fit':fs,'oc_range_minutes':float(np.ptp(fs['linear']['residual_cycles'])/f*1440),'minimax_constant_clock_residual_minutes':float(lp.fun/f*1440)}
        configs.append(res);vgg=groups(val,rad,label);te={'radius':rad,'model':label,'eclipses':{}}
        for key,g in vgg.items():
            v=g[0];t=v['epoch_bmjd_tdb'];obs=v['shift_cycles'];ve=max(v['phase_errors'].values());z={}
            for name in ['linear','quadratic']:
                m=conf['fits'][key][name];x=np.array([1,(t-T0)/1000,((t-T0)/1000)**2])[:len(m['beta'])];pred=x@np.array(m['beta']);var=x@np.array(m['covariance'])@x+ve*ve
                z[name]={'observed':obs,'predicted':float(pred),'residual_minutes':float((obs-pred)/f*1440),'sigma_minutes':float(np.sqrt(var)/f*1440),'z':float((obs-pred)/np.sqrt(var))}
            te['eclipses'][key]=z
        tests.append(te)
    main=next(c for c in configs if c['radius']==1.5 and c['model']=='main');sens={}
    for key in ['primary','secondary','common']:
        ym=np.array([v['shift_cycles'] for v in main['eclipses'][key]['points']]);rr=[]
        for co in configs:
            y=np.array([v['shift_cycles'] for v in co['eclipses'][key]['points']]);d=(y-ym);d-=np.mean(d);rr.append(float(np.max(abs(d))/f*1440))
        sens[key]={'max_aligned_model_shift_minutes':max(rr),'oc_range_minutes':[min(c['eclipses'][key]['oc_range_minutes'] for c in configs),max(c['eclipses'][key]['oc_range_minutes'] for c in configs)]}
    out={'oid':OID,'fref':f,'configs':configs,'method_sensitivity':sens,'reserved_sector43_tests':tests}
    (ROOT/'results/v7_nsvs_summary.json').write_text(json.dumps(out,indent=2))
    print('Main',[(k,v['oc_range_minutes'],v['minimax_constant_clock_residual_minutes'],v['fit']['pdot_s_year'],v['fit']['pdot_sigma_s_year'],v['fit']['linear']['chi'],v['fit']['quadratic']['chi']) for k,v in main['eclipses'].items()])
    print('Sensitivity',sens);print('Reserved',next(c for c in tests if c['radius']==1.5 and c['model']=='main'))
