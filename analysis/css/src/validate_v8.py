"""Evaluate saved predictions and summarize the CSS primary-eclipse result."""
from freeze_predictions_v7 import *
from scipy.optimize import linprog

def tests(p,r,config_key='configurations'):
    out=[]
    for co in p[config_key]:
        rad,label=co['radius'],co['model'];gg=groups(r,rad,label);res={'radius':rad,'model':label,'components':{}}
        for key,points in gg.items():
            entries=[]
            for v in points:
                t=v['epoch_bmjd_tdb'];obs=v['shift_cycles'];ve=max(v['phase_errors'].values());ans={'epoch_bmjd_tdb':t,'models':{}}
                if 'fits' in co:
                    for name in ['linear','quadratic']:
                        m=co['fits'][key][name];x=np.array([1,(t-T0)/1000,((t-T0)/1000)**2])[:len(m['beta'])];pred=x@np.array(m['beta']);var=x@np.array(m['covariance'])@x+ve*ve
                        ans['models'][name]={'residual_minutes':float((obs-pred)/r['fref']*1440),'sigma_minutes':float(np.sqrt(var)/r['fref']*1440),'z':float((obs-pred)/np.sqrt(var))}
                else:
                    a=co['anchors'][key];ta=a['epoch_bmjd_tdb'];ae=max(a['phase_errors'].values());x=np.array([(t-ta)/3000,((t-T0)/1000)**2-((ta-T0)/1000)**2])
                    for name,m in p['r_models'].items():
                        pred=a['shift_cycles']-(m['f']-r['fref'])*(t-ta)-m['q']*x[1];xx=x[:m['degree']];var=max(xx@np.array(cov)@xx for cov in m['covariance_scaled_f_q_c'].values())+ae*ae+ve*ve
                        ans['models'][name]={'residual_minutes':float((obs-pred)/r['fref']*1440),'sigma_minutes':float(np.sqrt(var)/r['fref']*1440),'z':float((obs-pred)/np.sqrt(var))}
                entries.append(ans)
            res['components'][key]=entries
        out.append(res)
    return out

def summary(d,v,p,key):
    r=dict(d,sectors=sorted(d['sectors']+v['sectors'],key=lambda x:x['sector']));f=r['fref'];configs=[]
    for co in p[key]:
        res={'radius':co['radius'],'model':co['model'],'components':{}}
        for label,pts in groups(r,co['radius'],co['model']).items():
            fs=timing_fit(pts,f);y=np.array([x['shift_cycles'] for x in pts]);t=np.array([x['epoch_bmjd_tdb'] for x in pts]);X=np.c_[np.ones(len(t)),(t-T0)/1000]
            lp=linprog([0,0,1],A_ub=np.r_[np.c_[X,-np.ones(len(t))],np.c_[-X,-np.ones(len(t))]],b_ub=np.r_[y,-y],bounds=[(None,None),(None,None),(0,None)],method='highs');assert lp.success
            res['components'][label]={'points':pts,'fit':fs,'oc_range_minutes':float(np.ptp(fs['linear']['residual_cycles'])/f*1440),'minimax_constant_clock_residual_minutes':float(lp.fun/f*1440)}
        configs.append(res)
    main=next(c for c in configs if c['radius']==1.5 and c['model']=='main');sensitivity={}
    for k in ['primary','secondary','common']:
        ym=np.array([x['shift_cycles'] for x in main['components'][k]['points']]);diffs=[]
        for co in configs:
            diff=np.array([x['shift_cycles'] for x in co['components'][k]['points']])-ym;diff-=np.mean(diff);diffs.append(float(np.max(np.abs(diff))/f*1440))
        ranges=[x['components'][k]['oc_range_minutes'] for x in configs]
        sensitivity[k]={'oc_range_minutes':[min(ranges),max(ranges)],'max_aligned_model_difference_minutes':max(diffs)}
    return {'configs':configs,'sensitivity':sensitivity,'reserved_tests':tests(p,v,key)}

if __name__=='__main__':
    preds=json.loads((ROOT/'results/v8_prediction_frozen.json').read_text());val=json.loads((ROOT/'results/v8_tess_validation.json').read_text());disc=json.loads((ROOT/'results/v8_tess_discovery.json').read_text());out=[]
    central='--central-only' in sys.argv
    for p in ([] if central else preds['targets']):
        r=next(x for x in val if x['oid']==p['oid']);test=tests(p,r);out.append({'oid':p['oid'],'tests':test});print('RESERVED',p['oid'],test[1]['components'],flush=True)
    if not central:(ROOT/'results/v8_reserved_assessment.json').write_text(json.dumps(out,indent=2))
    oid=658204400013719;p=next(x for x in preds['targets'] if x['oid']==oid);d=next(x for x in disc if x['oid']==oid);v=next(x for x in val if x['oid']==oid)
    ea_d=json.loads((ROOT/'results/v8_13719_ea_discovery.json').read_text());ea_v=json.loads((ROOT/'results/v8_13719_ea_validation.json').read_text())
    ss={'oid':oid,'fref':p['fref'],'versions':{'generic_width_018':summary(d,v,p,'configurations'),'eclipse_width_012':summary(ea_d,ea_v,p,'ea_configurations')}}
    (ROOT/'results/v8_13719_summary.json').write_text(json.dumps(ss,indent=2))
    for name,z in ss['versions'].items():
        main=z['configs'][1];print(name,[(k,c['oc_range_minutes'],c['fit']['pdot_s_year'],c['fit']['pdot_sigma_s_year'],c['fit']['linear']['chi'],c['fit']['quadratic']['chi']) for k,c in main['components'].items()]);print('SENSITIVITY',z['sensitivity']);print('EA RESERVED',z['reserved_tests'][1]['components'])
