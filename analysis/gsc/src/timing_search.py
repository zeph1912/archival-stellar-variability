"""Exploratory quadratic-phase screening; independent bands are untouched here.

The original 257 retained light curves were selected using their whole baseline,
so the temporal split is a prediction diagnostic, not untouched validation.
Eclipsing-variable classifications are used only if VSX separation <2 arcsec.
All frequencies are cycles/day; q is cycles per (1000 days)^2. Orbital Pdot is
-2*q/f**2/1e6 * 365.25 days/year. Fixed Fourier order = 8.
"""
from pathlib import Path
import sys,json,time
import numpy as np
import pandas as pd
from scipy.optimize import minimize,minimize_scalar
from concurrent.futures import ProcessPoolExecutor

ROOT=Path(__file__).resolve().parents[1]
PRE=ROOT/'raw/screen_inputs'
if not PRE.exists():PRE=ROOT.parent/'recovered/ZTF_secondary_period_analysis/prior/extracted'
T0=59580.; FLOOR=.015; H=8

def rawpath(p):
    p=Path(p)
    return p if p.is_absolute() else ROOT/p

def design(t,f,q,h=H):
    yr=np.floor((t-58119)/365.25).astype(int)
    phase=2*np.pi*(f*(t-T0)+q*((t-T0)/1000)**2)
    return np.column_stack([*[yr==j for j in np.unique(yr)],
      *[z for k in range(1,h+1) for z in (np.sin(k*phase),np.cos(k*phase))]])

def fit(t,y,e,f,q,h=H):
    X=design(t,f,q,h);w=1/np.sqrt(e*e+FLOOR**2)
    b=np.linalg.lstsq(X*w[:,None],y*w,rcond=None)[0]
    return float(np.sum(((y-X@b)*w)**2)),b

def optimize(t,y,e,f0,drift=True,h=H):
    scale=1/np.ptp(t)
    def obj(z):return fit(t,y,e,f0+z[0]*scale,z[1] if drift else 0,h)[0]
    if not drift:
        # A catalogue frequency can be several narrow high-harmonic lobes from
        # the actual optimum. Bracket minima on a grid before local refinement.
        grid=np.linspace(-1.5,1.5,121);cc=np.array([obj([z]) for z in grid]);runs=[]
        for j in np.argsort(cc)[:5]:
            a,b=grid[max(0,j-1)],grid[min(len(grid)-1,j+1)]
            z=minimize_scalar(lambda x:obj([x]),bounds=(a,b),method='bounded',options={'xatol':1e-10});runs.append(z)
        z=min(runs,key=lambda x:x.fun);f=f0+z.x*scale;c,b=fit(t,y,e,f,0,h)
        return dict(f=float(f),q=0.,chi=c,beta=b.tolist())
    runs=[]
    for q in ([-.08,0,.08] if drift else [0]):
        z=minimize(obj,[0,q] if drift else [0],method='Nelder-Mead',
          options={'maxiter':250,'xatol':2e-7,'fatol':1e-6})
        if abs(z.x[0])<1.5 and (not drift or abs(z.x[1])<.5):runs.append(z)
    if not runs:raise ValueError('all fits escaped search domain')
    z=min(runs,key=lambda a:a.fun);f=f0+z.x[0]*scale;q=z.x[1] if drift else 0
    c,b=fit(t,y,e,f,q,h)
    return dict(f=float(f),q=float(q),chi=c,beta=b.tolist())

def temporal(t,y,e,f0,h=H):
    a=t<T0;v=~a
    out={}
    for name,d in [('linear',False),('quadratic',True)]:
        r=optimize(t[a],y[a],e[a],f0,d,h)
        wave=design(t[v],r['f'],r['q'],h)[:,-2*h:]@np.array(r['beta'][-2*h:])
        yr=np.floor((t[v]-58119)/365.25).astype(int)
        X=np.column_stack([yr==j for j in np.unique(yr)]).astype(float)
        w=1/np.sqrt(e[v]**2+FLOOR**2); b=np.linalg.lstsq(X*w[:,None],(y[v]-wave)*w,rcond=None)[0]
        r['prediction_chi']=float(np.sum(((y[v]-wave-X@b)*w)**2))
        out[name]=r
    out['prediction_gain']=1-out['quadratic']['prediction_chi']/out['linear']['prediction_chi']
    return out

def work(row):
    oid=int(row['objectid']);out={k:row[k] for k in ['objectid','ra','dec','vsx_name','vsx_type','vsx_period','median']}
    try:
        t=np.asarray(row['t'],float);y=np.asarray(row['y'],float);e=np.asarray(row['e'],float)
        f0=1/float(row['vsx_period'])
        # Require the prior blind frequency to be the orbital frequency or twice it.
        if min(abs(row['frequency']/f0-z) for z in [1,2])>.03:
            return dict(out,status='period_relation_failed')
        a=optimize(t,y,e,f0,False);b=optimize(t,y,e,a['f'],True)
        out.update(status='screened',n=len(t),baseline=float(np.ptp(t)),linear=a,quadratic=b,
          gain=1-b['chi']/a['chi'],delta_bic=a['chi']-b['chi']-np.log(len(t)),
          pdot_day_per_year=-2*b['q']/b['f']**2/1e6*365.25)
        if out['delta_bic']>20 and out['gain']>.03:
            out['temporal']=temporal(t,y,e,a['f'])
    except Exception as exc:out.update(status='failed',error=repr(exc))
    return out

def load():
    rows=[]
    for stage in ['ztf_dr24_extended','ztf_dr24_stage3']:
        p=PRE/stage/'results';r=pd.read_csv(p/'period_results.csv');c=pd.read_parquet(p/'discovery_curves.parquet')
        d=r.merge(c[['objectid','t','y','e']],on='objectid').drop_duplicates('objectid')
        m=(d.vsx_sep_arcsec<2)&d.vsx_type.fillna('').str.match('E')&(d.vsx_period>0)&(d.vsx_period<5)
        rows+=d[m].to_dict('records')
    return rows

if __name__=='__main__':
    suffix='_corrected' if '--corrected' in sys.argv else ''
    rows=load();out=[];start=time.time()
    (ROOT/f'results/timing_screen_definition{suffix}.json').write_text(json.dumps({
      'created_utc':pd.Timestamp.now(tz='UTC').isoformat(),'sample_n':len(rows),
      'objectids':[int(r['objectid']) for r in rows],
      'fourier_order':H,'q_domain':[-.5,.5],'discovery_split_hmjd':T0,
      'promotion_thresholds':{'delta_bic':20,'fractional_chi_reduction':.03},
      'status':'exploratory; prior all-time source selection; fresh g needed'},indent=2))
    with ProcessPoolExecutor(max_workers=4) as pool:
        for r in pool.map(work,rows):
            out.append(r)
            (ROOT/f'results/timing_screen{suffix}.json').write_text(json.dumps(out,indent=2))
            print(len(out),len(rows),r['objectid'],r.get('gain'),r.get('pdot_day_per_year'),
              r.get('temporal',{}).get('prediction_gain'),'seconds',round(time.time()-start),flush=True)
