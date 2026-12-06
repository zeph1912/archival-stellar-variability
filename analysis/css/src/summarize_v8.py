"""Separate common timing curvature from differential eclipse-centre motion."""
from freeze_predictions_v7 import *

def differential_fit(points,f):
    t=np.array([p['epoch_bmjd_tdb'] for p in points]);y=np.array([p['shift_cycles'] for p in points]);e=np.array([max(p['phase_errors'].values()) for p in points]);x=(t-T0)/1000
    out={}
    for name,n in [('constant',1),('linear',2)]:
        X=np.c_[np.ones(len(t)),x][:,:n];A=X/e[:,None];b=np.linalg.lstsq(A,y/e,rcond=None)[0];cov=np.linalg.inv(A.T@A);res=y-X@b
        out[name]={'beta':b.tolist(),'covariance':cov.tolist(),'chi':float(np.sum((res/e)**2)),'dof':len(t)-n,'residual_cycles':res.tolist()}
    out['slope_minutes_year']=float(out['linear']['beta'][1]/f*1440/1000*365.25)
    out['slope_sigma_minutes_year']=float(np.sqrt(out['linear']['covariance'][1][1])/f*1440/1000*365.25)
    return out

def assess(r):
    out={'oid':r['oid'],'fref':r['fref'],'reference_centres':r['centres'],'configurations':[]}
    for rad,label in [(1,'main'),(1.5,'main'),(2,'main'),(1.5,'order4'),(1.5,'order8'),(1.5,'narrow'),(1.5,'wide'),(1.5,'no_slope')]:
        gg=groups(r,rad,label)
        gg['differential']=[dict(epoch_bmjd_tdb=(a['epoch_bmjd_tdb']+b['epoch_bmjd_tdb'])/2,shift_cycles=(b['shift_cycles']-a['shift_cycles'])/2,phase_errors={k:(a['phase_errors'][k]+b['phase_errors'][k])/2 for k in a['phase_errors']}) for a,b in zip(gg['primary'],gg['secondary'])]
        co={'radius':rad,'model':label,'components':{}}
        for key,pts in gg.items():
            fit=differential_fit(pts,r['fref']) if key=='differential' else timing_fit(pts,r['fref'])
            co['components'][key]={'points':pts,'fit':fit,'range_minutes':float(np.ptp([p['shift_cycles'] for p in pts])/r['fref']*1440),'boundary':any(p.get('boundary',False) for p in pts)}
        out['configurations'].append(co)
    return out

if __name__=='__main__':
    rows=json.loads((ROOT/'results/v8_tess_discovery.json').read_text());out=[]
    for r in rows:
        if len(r['sectors'])<3:continue
        z=assess(r);out.append(z);co=z['configurations'][1]
        print(r['oid'],[(key,round(v['fit']['linear']['chi'],2),round(v['fit'].get('pdot_s_year',v['fit'].get('slope_minutes_year',0)),5),round(v['fit'].get('pdot_sigma_s_year',v['fit'].get('slope_sigma_minutes_year',0)),5),v['boundary']) for key,v in co['components'].items()],flush=True)
    (ROOT/'results/v8_discovery_components.json').write_text(json.dumps(out,indent=2))
