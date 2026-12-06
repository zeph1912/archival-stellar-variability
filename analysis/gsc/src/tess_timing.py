"""Independent per-sector periods, with exposure integration and block errors."""
from timing_search import *
from scipy.optimize import minimize_scalar
from scipy.interpolate import BSpline
from astropy.io import fits
from astropy.wcs import WCS

def load(path,row):
    with fits.open(path) as hd:
        d=hd[1].data;w=WCS(hd[2].header);x,y=w.world_to_pixel_values(row['ra'],row['dec']);flux=d['FLUX'].astype(float);err=d['FLUX_ERR'].astype(float);t=d['TIME'].astype(float)+hd[1].header['BJDREFI']-2400000.5;quality=d['QUALITY'];cad=hd[1].header['TIMEDEL']
        assert hd[1].header['TIMESYS']=='TDB'
    cache=ROOT/f'results/{Path(path).stem}_target_times.npz'
    if not cache.exists():raise FileNotFoundError('Run make_tess_time_correction.py before TESS analysis')
    t=np.load(cache)['bmjd_tdb_approx'];assert len(t)==len(flux)
    iy,ix=np.indices(flux.shape[1:]);dist=np.hypot(ix-x,iy-y);bg=np.nanmedian(flux[:,dist>4],axis=1)
    ok=(quality==0)&np.isfinite(t)&np.isfinite(bg)&np.all(np.isfinite(flux[:,dist<=2]),axis=1)
    ix=np.argsort(t[ok]);return t[ok][ix],flux[ok][ix],err[ok][ix],bg[ok][ix],dist,[float(x),float(y)],float(cad)

def nuisance(t,bg):
    labels=np.cumsum(np.r_[0,np.diff(t)>.3]);blocks=[]
    for lab in np.unique(labels):
        m=labels==lab;a,b=t[m].min(),t[m].max()
        if b-a<1:
            blocks.append(m[:,None].astype(float));continue
        knots=np.r_[[a]*4,np.arange(a+3,b,3),[b]*4];bb=BSpline.design_matrix(t[m],knots,3).toarray();z=np.zeros((len(t),bb.shape[1]));z[m]=bb;blocks.append(z)
    blocks.append(((bg-np.median(bg))/np.std(bg))[:,None]);return np.column_stack(blocks)

def wave(t,f,h,cad):
    ph=2*np.pi*(t-np.mean(t))*f
    return np.column_stack([v*np.sinc(k*f*cad) for k in range(1,h+1) for v in (np.sin(k*ph),np.cos(k*ph))])

def solve(X,y,w):
    b=np.linalg.lstsq(X*w[:,None],y*w,rcond=None)[0];r=y-X@b;return float(np.sum((r*w)**2)),b,r

def fitperiod(t,y,e,N,f0,cad,h=8,flex=False):
    w=1/np.maximum(e,np.nanmedian(e)*.25)
    def mat(f):
        W=wave(t,f,h,cad)
        if flex:
            z=(t-np.mean(t))/np.ptp(t)
            return np.column_stack([N,W[:,:4]*z[:,None],W[:,:4]*(z*z)[:,None],W])
        return np.column_stack([N,W])
    f=f0
    for it in range(5):
        span=.15/np.ptp(t);grid=np.linspace(f0-span,f0+span,31);cc=[solve(mat(z),y,w)[0] for z in grid];ix=int(np.argmin(cc));a,b=grid[max(0,ix-1)],grid[min(len(grid)-1,ix+1)]
        opt=minimize_scalar(lambda z:solve(mat(z),y,w)[0],bounds=(a,b),method='bounded',options={'xatol':1e-12});f=float(opt.x);c,b,res=solve(mat(f),y,w)
        if it<4:
            sig=max(1.4826*np.median(abs(res-np.median(res))),np.median(e));w=1/np.sqrt(e*e+sig*sig)*(5/(4+(res/sig)**2))**.5
    X=mat(f);der=((mat(f+1e-7)-mat(f-1e-7))@b)/2e-7;A=X*w[:,None];dp=der*w-A@np.linalg.lstsq(A,der*w,rcond=None)[0]
    errors={}
    for days in [.5,1,2]:
        lab=np.floor((t-t.min())/days).astype(int);un=np.unique(lab);scores=np.array([np.sum(dp[lab==n]*res[lab==n]*w[lab==n]) for n in un]);se=np.sqrt(np.sum(scores**2)*len(un)/max(1,len(un)-1)*len(t)/(len(t)-X.shape[1]-1))/np.sum(dp**2)
        errors[str(days)]={'frequency_se':float(se),'period_se_seconds':float(se/f**2*86400),'blocks':len(un)}
    c0,_,_=solve(N,y,w);return {'f':f,'period_days':1/f,'frequency_errors':errors,'gain_over_trend':1-c/c0,'model_coefficients':b.tolist(),'robust':True},X@b,res,w

if __name__=='__main__':
    flexible='--flex' in sys.argv; suffix='_flex' if flexible else ''
    rows=json.loads((ROOT/'results/tess_timing_frozen.json').read_text())['targets'];out=[]
    dest=ROOT/f'results/tess_sector_periods{suffix}.json';out=json.loads(dest.read_text()) if dest.exists() else []
    for row in rows:
        oid=int(row['objectid'])
        for path in sorted((ROOT/'raw/tess').glob(f'{oid}_s*.fits')):
            sector=int(path.stem.split('_s')[-1])
            if any(r['oid']==oid and r['sector']==sector for r in out):continue
            t,flux,err,bg,dist,xy,cad=load(path,row);N=nuisance(t,bg);f0=row['quadratic']['f']+2*row['quadratic']['q']*(np.mean(t)-T0)/1e6;res={'oid':oid,'sector':sector,'n':len(t),'mean_bmjd_tdb':float(np.mean(t)),'target_xy':xy,'apertures':[],'cadence_days':cad}
            for rad in [1,1.5,2]:
                m=dist<=rad;raw=flux[:,m].sum(axis=1);norm=np.median(raw);assert norm>0;y=raw/norm;e=np.sqrt((err[:,m]**2).sum(axis=1))/norm
                r,model,rr,w=fitperiod(t,y,e,N,f0,cad,flex=flexible);r.update(radius=rad,normalization=norm,low_harmonic_shape_evolution=flexible);res['apertures'].append(r)
                if rad==1.5:
                    pd.DataFrame({'bmjd_tdb':t,'flux':y,'error':e,'background':bg,'model':model,'residual':rr,'weight':w}).to_csv(ROOT/f'results/{oid}_tess_s{sector}{suffix}.csv',index=False)
                    X=np.column_stack([N,wave(t,r['f'],8,cad)]);b=np.linalg.lstsq(X*w[:,None],flux.reshape(len(t),-1)*w[:,None],rcond=None)[0];am=np.sqrt(np.sum(b[-16:]**2,axis=0)).reshape(flux.shape[1:]);res['variable_max_pixel_xy']=list(map(int,np.unravel_index(np.argmax(am),am.shape)))[::-1];np.savez_compressed(ROOT/f'results/{oid}_tess_s{sector}{suffix}_pixels.npz',amplitude=am,median=np.median(flux,axis=0),target_xy=xy)
            out.append(res);dest.write_text(json.dumps(out,indent=2));print(oid,sector,[(a['radius'],a['period_days'],a['frequency_errors']['1']['period_se_seconds'],a['gain_over_trend']) for a in res['apertures']],flush=True)
