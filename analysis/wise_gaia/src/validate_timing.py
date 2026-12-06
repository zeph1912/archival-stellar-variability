"""Independent-filter and evolving-waveform diagnostics for the frozen shortlist."""
from timing_search import *

def clean(d,strict=False):
    m=(d.catflags==0)&(d.magerr>0)&(d.magerr<.15)&np.isfinite(d.hjd)&np.isfinite(d.mag)
    if strict:m &= (d.chi<1.5)&(abs(d.sharp)<.2)&(d.airmass<1.5)&(d.magerr<.08)
    return d[m].sort_values('hjd').drop_duplicates('hjd')

def arr(d):return (d.bmjd_tdb.to_numpy() if 'bmjd_tdb' in d else d.hjd.to_numpy()-2400000.5),d.mag.to_numpy(),d.magerr.to_numpy()

def matrix(t,f,q,h=8,flex=0,meta=None):
    X=design(t,f,q,h)
    if flex:
        yr=np.floor((t-58119)/365.25).astype(int);levels=np.unique(yr)
        extra=[X[:,-2*h+j]*(yr==k) for k in levels[1:] for j in range(2*flex)]
        X=np.column_stack([X,*extra])
    if meta is not None:X=np.column_stack([X,meta])
    return X

def regression(X,y,e):
    w=1/np.sqrt(e*e+FLOOR**2);b=np.linalg.lstsq(X*w[:,None],y*w,rcond=None)[0]
    return float(np.sum(((y-X@b)*w)**2)),b

def fitted(d,f0,q0,h=8,flex=0,meta=False,drift=True):
    t,y,e=arr(d);scale=1/np.ptp(t);M=None
    if meta:
        M=d[['chi','sharp','airmass','magzp','magzprms','limitmag','clrcoeff']].to_numpy()
        M=np.nan_to_num((M-np.nanmedian(M,axis=0))/np.nanstd(M,axis=0))
    def fun(z):return regression(matrix(t,f0+scale*z[0],z[1] if drift else 0,h,flex,M),y,e)[0]
    z=minimize(fun,[0,q0] if drift else [0],method='Nelder-Mead',options={'maxiter':350,'xatol':1e-8,'fatol':1e-6})
    f=f0+scale*z.x[0];q=z.x[1] if drift else 0;X=matrix(t,f,q,h,flex,M);c,b=regression(X,y,e)
    return dict(f=float(f),q=float(q),chi=c,beta=b.tolist(),n=len(t),npar=X.shape[1],
      pdot_s_year=float(-2*q/f**2/1e6*365.25*86400),success=bool(z.success))

def run(row,path):
    raw=pd.read_csv(path);oid=int(row['objectid']);c=raw.groupby('oid').agg(ra=('ra','median'),dec=('dec','median'),n=('mag','size'),band=('filtercode','first'))
    c['sep']=np.hypot((c.ra-row['ra'])*np.cos(np.deg2rad(row['dec'])),c.dec-row['dec'])*3600
    g=c[(c.sep<1.5)&(c.band=='zg')].sort_values('n',ascending=False)
    out={k:row[k] for k in ['objectid','ra','dec','vsx_name','vsx_type']};out['bands']={}
    for band,bid in [('r',oid)]+([('g',int(g.index[0]))] if len(g) else []):
        d=clean(raw[raw.oid==bid]);t,y,e=arr(d);f0=row['quadratic']['f'];q0=row['quadratic']['q'];models={}
        for label,h,flex,strict,meta in [('default',8,0,False,False),('strict',8,0,True,False),('flex2',8,2,False,False),('h4',4,0,False,False),('h12',12,0,False,False),('metadata',8,0,False,True)]:
            dd=clean(raw[raw.oid==bid],strict);a=fitted(dd,f0,0,h,flex,meta,False);b=fitted(dd,f0,q0,h,flex,meta,True)
            models[label]={'linear':a,'quadratic':b,'gain':1-b['chi']/a['chi'],'delta_bic':a['chi']-b['chi']-np.log(len(dd))}
        # Conditional model comparison at frozen r-derived timing laws; g shape
        # is fitted independently to account for wavelength-dependent morphology.
        ca,ba=fit(t,y,e,row['linear']['f'],0);cb,bb=fit(t,y,e,f0,q0)
        out['bands'][band]={'oid':bid,'n':len(d),'frozen_r_timing_gain':1-cb/ca,'models':models}
    return out

if __name__=='__main__':
    rows=json.loads((ROOT/'results/timing_followup_frozen.json').read_text())
    got={r['oid']:r for r in json.loads((ROOT/'results/timing_retrieval.json').read_text())}
    dest=ROOT/'results/timing_g_validation.json'
    out=json.loads(dest.read_text()) if dest.exists() else []
    for row in rows:
        oid=int(row['objectid']);rr=got.get(oid,{})
        if any(r.get('objectid')==oid and 'bands'in r for r in out):continue
        if rr.get('status') not in ['success','reused']:continue
        try:r=run(row,rawpath(rr['path']))
        except Exception as exc:r={'objectid':oid,'error':repr(exc)}
        out.append(r);(ROOT/'results/timing_g_validation.json').write_text(json.dumps(out,indent=2))
        for b,v in r.get('bands',{}).items():
            print(oid,b,v['n'],'frozen gain',round(v['frozen_r_timing_gain'],3),[(k,round(x['quadratic']['pdot_s_year'],4),round(x['gain'],3)) for k,x in v['models'].items()],flush=True)
