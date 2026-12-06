from pathlib import Path
import json,numpy as np,pandas as pd
ROOT=Path(__file__).resolve().parent
DATA=ROOT/'data/eclipse_timing';DATA.mkdir(exist_ok=True)
def read(path):return json.loads(path.read_text())
def save(name,rows):pd.DataFrame(rows).to_csv(DATA/name,index=False)

rows=[]
def collect(x,name):
    if isinstance(x,list):
        for a in x:collect(a,name)
        return
    for s in x['sectors']:
        ap=next(a for a in s['apertures'] if a['radius']==1.5)
        for label,p in zip(['primary','secondary'],ap['models']['main']):
            rows.append(dict(source=name,oid=x['oid'],sector=s['sector'],eclipse=label,epoch_bmjd_tdb=p['epoch_bmjd_tdb'],shift_cycles=p['shift_cycles'],phase_error_cycles=max(p['phase_errors'].values()),fref=x['fref']))
r=ROOT/'analysis'
for x in read(r/'wise_gaia/results/tess_local_eclipses_matched_cadence.json'):
    collect(x,'WISE J045717' if x['oid']==610215300000743 else 'Gaia DR3 156848116842981504')
collect(read(r/'gsc/results/v6_gsc_all_timings.json'),'GSC 02388-00002')
for n in ['discovery','validation']:
    collect(read(r/('nsvs/results/v7_tess_'+n+'.json')),'NSVS 6829668')
    collect(read(r/('css/results/v8_13719_ea_'+n+'.json')),'CSS J050120')
d=pd.DataFrame(rows).drop_duplicates(['oid','sector','eclipse']).sort_values(['oid','eclipse','epoch_bmjd_tdb']);fits=[]
assert len(d)==46
for (oid,kind),g in d.groupby(['oid','eclipse']):
    t=(g.epoch_bmjd_tdb.to_numpy()-59580)/1000;y=g.shift_cycles.to_numpy()/g.fref.to_numpy()*1440;e=g.phase_error_cycles.to_numpy()/g.fref.to_numpy()*1440
    X=np.column_stack([np.ones(len(t)),t]);b=np.linalg.lstsq(X/e[:,None],y/e,rcond=None)[0]
    oc=y-X@b;XX=np.column_stack([X,t*t]);bb=np.linalg.solve((XX/e[:,None]).T@(XX/e[:,None]),(XX/e[:,None]).T@(oc/e))
    cov=np.linalg.inv((XX/e[:,None]).T@(XX/e[:,None]));chi_lin=float(np.sum((oc/e)**2));chi_quad=float(np.sum(((oc-XX@bb)/e)**2))
    d.loc[g.index,'oc_minutes']=oc;d.loc[g.index,'error_minutes']=e
    fits.append(dict(oid=int(oid),eclipse=kind,source=g.source.iloc[0],n=len(t),linear_removed=b.tolist(),quadratic_oc=bb.tolist(),chi_linear=chi_lin,chi_quadratic=chi_quad,pdot_s_year=float(2*bb[2]/1440/1e6/g.fref.iloc[0]*365.25*86400),pdot_error=float(2*np.sqrt(cov[2,2])/1440/1e6/g.fref.iloc[0]*365.25*86400)))
d.to_csv(DATA/'tess_eclipse_centres.csv',index=False);(DATA/'independent_timing_fits.json').write_text(json.dumps(fits,indent=2))
pd.read_csv(r/'linear/results/seasonal_timing.csv').to_csv(DATA/'linear_seasonal_timing.csv',index=False)
# Check the independent linear algebra against published rounded primary fits.
by={ (v['oid'],v['eclipse']):v for v in fits }
assert abs(by[(657201400029712,'primary')]['chi_quadratic']-.828)<.02
assert abs(by[(657201400029712,'primary')]['pdot_s_year']-16.32)<.1
assert abs(by[(610215300000743,'primary')]['pdot_s_year']-.05624)<.0002
assert all(v['chi_quadratic']<=v['chi_linear']+1e-8 for v in fits)
print('Exported 46 TESS centres; independent weighted fits passed.')
