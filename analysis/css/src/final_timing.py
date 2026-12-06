"""Shared r/g curvature, exact time-standard conversion, block bootstraps."""
from validate_timing import *
from astropy.time import Time
from astropy.coordinates import EarthLocation,SkyCoord
from astropy.utils import iers
import astropy.units as u
iers.conf.auto_download=False
IDS=[624216100003308,610215300000743,657201400029712,667202300007576]

def convert(d,ra,dec):
    loc=EarthLocation.from_geodetic(-116.863*u.deg,33.356*u.deg,1706*u.m);pos=SkyCoord(ra*u.deg,dec*u.deg)
    hjd=d.hjd.to_numpy();utc=Time(hjd,format='jd',scale='utc',location=loc)
    for i in range(3):utc=Time(hjd-utc.light_travel_time(pos,kind='heliocentric').to_value(u.day),format='jd',scale='utc',location=loc)
    bmjd=(utc.tdb+utc.light_travel_time(pos,kind='barycentric')).jd-2400000.5
    d=d.copy();d['bmjd_tdb']=bmjd;return d

def joint(data,f0,q0,flex=2,h=8,drift=True):
    def fun(z):
        f=f0+z[0]/3000;q=z[1] if drift else 0
        return sum(regression(matrix(t,f,q,h,flex),y,e)[0] for t,y,e in data)
    opt=minimize(fun,[0,q0] if drift else [0],method='Nelder-Mead',options={'maxiter':250,'xatol':1e-7,'fatol':1e-6})
    f=f0+opt.x[0]/3000;q=opt.x[1] if drift else 0
    return {'f':float(f),'q':float(q),'chi':float(opt.fun),'success':bool(opt.success),
      'pdot_s_year':float(-2*q/f**2/1e6*365.25*86400),'period_days_at_bmjd59580':float(1/f)}

def boot_job(job):
    data,f0,q0,days,seed=job;rng=np.random.default_rng(seed)
    labels=[np.floor((d[0]-58000)/days).astype(int) for d in data];alllab=np.unique(np.concatenate(labels));draw=rng.choice(alllab,len(alllab),replace=True);dd=[]
    for d,lab in zip(data,labels):
        ix=np.concatenate([np.flatnonzero(lab==k) for k in draw]);dd.append(tuple(a[ix] for a in d))
    return joint(dd,f0,q0)

if __name__=='__main__':
    checks=json.loads((ROOT/'results/timing_g_validation.json').read_text());retr={r['oid']:r for r in json.loads((ROOT/'results/timing_retrieval.json').read_text())};out=[]
    for r in checks:
        oid=int(r['objectid'])
        if oid not in IDS:continue
        raw=pd.read_csv(rawpath(retr[oid]['path']));data=[];bands={}
        for band,v in r['bands'].items():
            d=convert(clean(raw[raw.oid==v['oid']]),r['ra'],r['dec']);d.to_csv(ROOT/f'results/{oid}_{band}_barycentric.csv',index=False);data.append(arr(d));bands[band]=d
        f0=r['bands']['r']['models']['default']['quadratic']['f'];q0=r['bands']['r']['models']['default']['quadratic']['q']
        fits={}
        for h,flex in [(4,0),(8,0),(12,0),(8,2)]:
            a=joint(data,f0,0,flex,h,False);b=joint(data,f0,q0,flex,h,True);fits[f'h{h}_flex{flex}']={'linear':a,'quadratic':b,'gain':1-b['chi']/a['chi'],'delta_bic':a['chi']-b['chi']-np.log(sum(len(d[0]) for d in data))}
        best=fits['h8_flex2']['quadratic'];boot={}
        for days in [1,30]:
            jobs=[(data,best['f'],best['q'],days,20261030+oid%100000+i+10000*days) for i in range(400)]
            with ProcessPoolExecutor(max_workers=4) as pool:vals=list(pool.map(boot_job,jobs,chunksize=5))
            good=[v for v in vals if v['success'] and abs(v['q'])<.5];rates=[v['pdot_s_year'] for v in good]
            boot[str(days)]={'block_days':days,'requested':400,'successful':len(good),'rate_sigma':float(np.std(rates,ddof=1)),'rate_ci95':np.quantile(rates,[.025,.975]).tolist(),'fits':vals}
        res={'objectid':oid,'ra':r['ra'],'dec':r['dec'],'vsx_name':r['vsx_name'],'time_standard':'BJD_TDB minus 2400000.5; Palomar heliocentric correction inverted iteratively',
          'band_counts':{b:len(d) for b,d in bands.items()},'models':fits,'bootstrap':boot,
          'interpretation':'finite-baseline quadratic timing curvature; no permanent secular evolution or companion model inferred'}
        out.append(res);(ROOT/'results/final_timing_fits.json').write_text(json.dumps(out,indent=2));print(oid,best,'bootstrap',[(k,v['rate_ci95']) for k,v in boot.items()],flush=True)
