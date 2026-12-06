"""Measure TESS eclipse phases with the ZTF waveform as a timing reference."""
from analyze import *
from astropy.io import fits
from astropy.wcs import WCS
from astropy.coordinates import get_body_barycentric
from astropy.constants import c
from scipy.interpolate import BSpline

def read_cutout(path):
    with fits.open(path) as hd:
        d=hd[1].data;hh=hd[1].header
        assert hh['TIMESYS']=='TDB'
        raw_t=d['TIME'].astype(float)+hh['BJDREFI']+hh.get('BJDREFF',0.)-d['TIMECORR'].astype(float)
        goodtime=np.isfinite(raw_t)
        t=np.full(len(raw_t),np.nan)
        tt=Time(raw_t[goodtime],format='jd',scale='tdb')
        pos=SkyCoord(RA*u.deg,DEC*u.deg)
        delay=(get_body_barycentric('earth',tt).xyz.T@pos.cartesian.xyz/c).to_value(u.day)
        t[goodtime]=raw_t[goodtime]+delay-2400000.5
        fl=d['FLUX'].astype(float);er=d['FLUX_ERR'].astype(float)
        x,y=WCS(hd[2].header).world_to_pixel_values(RA,DEC)
        yy,xx=np.indices(fl.shape[1:]);dist=np.hypot(xx-x,yy-y)
        bg=np.nanmedian(fl[:,dist>4],axis=1)
        good=(d['QUALITY']==0)&np.isfinite(t)&np.isfinite(bg)&np.all(np.isfinite(fl[:,dist<=2]),axis=1)
        order=np.flatnonzero(good)[np.argsort(t[good])]
        return t[order],fl[order],er[order],bg[order],dist,float(hh['TIMEDEL'])

def trends(t,bg):
    labels=np.cumsum(np.r_[0,np.diff(t)>.3]);blocks=[]
    for label in np.unique(labels):
        m=labels==label;a,b=t[m].min(),t[m].max()
        if b-a<1:blocks.append(m[:,None].astype(float));continue
        knots=np.r_[[a]*4,np.arange(a+3,b,3),[b]*4]
        A=BSpline.design_matrix(t[m],knots,3).toarray();B=np.zeros((len(t),A.shape[1]));B[m]=A;blocks.append(B)
    return np.column_stack(blocks+[((bg-np.median(bg))/np.std(bg))[:,None]])

def measure(t,y,e,bg,cad,coef,best):
    f=best['f'];ph=f*(t-T0);z=(t-np.mean(t))/np.ptp(t);low=harmonics(ph,2)
    N=np.column_stack([trends(t,bg),low,low*z[:,None]])
    guess=best['q']*((np.mean(t)-T0)/1000)**2
    def matrix(s):
        # Nine midpoint subsamples integrate the long-cadence exposure.
        wave=np.mean([10**(-.4*(harmonics(ph+s+f*dt,8)@coef)) for dt in ((np.arange(9)+.5)/9-.5)*cad],axis=0)
        return np.column_stack([N,wave])
    w=1/np.maximum(e,np.median(e)/4)
    for it in range(4):
        def obj(s):return regression(matrix(s),y,1/w)[0]
        grid=np.linspace(guess-.08,guess+.08,41);j=np.argmin([obj(s) for s in grid]);op=minimize_scalar(obj,bounds=(grid[max(0,j-1)],grid[min(40,j+1)]),method='bounded',options={'xatol':1e-10})
        X=matrix(op.x);chi,b,r=regression(X,y,1/w)
        if it<3:
            sig=max(1.4826*np.median(abs(r-np.median(r))),np.median(e));w=np.sqrt(5/(4+(r/sig)**2))/np.hypot(e,sig)
    der=(matrix(op.x+1e-6)-matrix(op.x-1e-6))@b/2e-6;A=X*w[:,None];v=der*w;v-=A@lstsq(A,v,lapack_driver='gelsy')[0];se={}
    for days in [.5,1,2]:
        lab=np.floor((t-t.min())/days).astype(int);scores=np.array([np.sum(v[lab==l]*r[lab==l]*w[lab==l]) for l in np.unique(lab)])
        se[str(days)]=float(np.sqrt(np.sum(scores**2)*len(scores)/(len(scores)-1)*len(t)/(len(t)-X.shape[1]-1))/np.sum(v*v))
    return {'n':len(t),'mean_bmjd_tdb':float(np.mean(t)),'phase':float(op.x),'phase_errors':se,'amplitude_scale':float(b[-1]),'expected_quadratic_phase':float(guess)},X@b,r

def main():
    summary=json.loads((OUT/'timing_analysis.json').read_text());best=summary['joint']['h8_annual2']['quadratic'];linear=summary['joint']['h8_annual2']['linear']
    d=pd.read_csv(OUT/'ztf_r_barycentric.csv');t,y,e=arrays(d);_,coef,_=regression(design(t,best['f'],best['q'],8,0),y,e);coef=coef[-16:]
    results=[]
    for sector in [22,49]:
        t,fl,er,bg,dist,cad=read_cutout(ROOT/f'raw/tess_s{sector}.fits')
        for rad in [1,1.5,2]:
            mask=dist<=rad;raw=fl[:,mask].sum(axis=1);norm=np.median(raw);y=raw/norm;e=np.sqrt((er[:,mask]**2).sum(axis=1))/norm
            res,model,r=measure(t,y,e,bg,cad,coef,best);res.update(sector=sector,radius=rad);results.append(res)
            if rad==1.5:pd.DataFrame({'bmjd_tdb':t,'flux':y,'error':e,'background':bg,'model':model,'residual':r}).to_csv(OUT/f'tess_s{sector}_fit.csv',index=False)
            print('TESS',res,flush=True)
    tests=[];boots=pd.read_csv(OUT/'bootstrap_30day.csv')
    for rad in [1,1.5,2]:
        a,b=[v for v in results if v['radius']==rad];dt=b['mean_bmjd_tdb']-a['mean_bmjd_tdb'];dq=((b['mean_bmjd_tdb']-T0)/1000)**2-((a['mean_bmjd_tdb']-T0)/1000)**2
        obs=b['phase']-a['phase'];obs_se=np.hypot(max(a['phase_errors'].values()),max(b['phase_errors'].values()));pred=best['q']*dq;pred_se=np.std((boots.f-best['f'])*dt+boots.q*dq,ddof=1)
        tests.append({'radius':rad,'observed_phase_change':obs,'tess_se_cycles':float(obs_se),'quadratic_prediction':pred,'ztf_bootstrap_prediction_se_cycles':float(pred_se),'quadratic_residual_sigma':float((obs-pred)/np.hypot(obs_se,pred_se)),'constant_period_prediction':(linear['f']-best['f'])*dt})
    (OUT/'external_checks.json').write_text(json.dumps({'tess':results,'comparisons':tests},indent=2));print(tests,flush=True)

if __name__=='__main__':main()
