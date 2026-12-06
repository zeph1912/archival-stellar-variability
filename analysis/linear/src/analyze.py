"""Independent timing fits for LINEAR 2542844 using public ZTF photometry."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['OMP_NUM_THREADS']='1'
from pathlib import Path
import json,time
import numpy as np
import pandas as pd
from scipy.linalg import lstsq
from scipy.optimize import minimize,minimize_scalar
from astropy.time import Time
from astropy.coordinates import EarthLocation,SkyCoord
from astropy.utils import iers
import astropy.units as u
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
iers.conf.auto_download=False
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'results';OUT.mkdir(exist_ok=True)
T0=59580.;FREF=1/.363041567;FSCALE=1/3000.
RA=178.39026494;DEC=29.46368592
IDS={'r':624216100003308,'g':624116100017196,'i':624316100004082}

def clean(d,strict=False):
    ok=(d.catflags==0)&np.isfinite(d.hjd)&np.isfinite(d.mag)&(d.magerr>0)&(d.magerr<.15)
    if strict:ok&=(d.chi<1.5)&(abs(d.sharp)<.2)&(d.airmass<1.5)&(d.magerr<.08)
    return d[ok].sort_values('hjd').drop_duplicates('hjd').copy()

def convert(d):
    site=EarthLocation.from_geodetic(-116.863*u.deg,33.356*u.deg,1706*u.m);pos=SkyCoord(RA*u.deg,DEC*u.deg)
    hjd=d.hjd.to_numpy();geo=Time(hjd,format='jd',scale='utc',location=site)
    for _ in range(3):geo=Time(hjd-geo.light_travel_time(pos,kind='heliocentric').to_value(u.day),format='jd',scale='utc',location=site)
    d=d.copy();d['bmjd_tdb']=(geo.tdb+geo.light_travel_time(pos,kind='barycentric')).jd-2400000.5
    return d

def annual(t):
    lab=np.floor((np.asarray(t)-58119)/365.25).astype(int)
    return np.column_stack([lab==a for a in np.unique(lab)]).astype(float)

def harmonics(phase,h,derivative=False):
    k=np.arange(1,h+1);a=2*np.pi*np.asarray(phase)[:,None]*k
    W=np.empty((len(a),2*h));W[:,::2]=np.sin(a);W[:,1::2]=np.cos(a)
    if not derivative:return W
    D=np.empty_like(W);D[:,::2]=2*np.pi*k*np.cos(a);D[:,1::2]=-2*np.pi*k*np.sin(a)
    return W,D

def design(t,f,q,h=8,flex=2,meta=None,derivs=False):
    tau=np.asarray(t)-T0;phase=f*tau+q*(tau/1000)**2;Y=annual(t)
    W,D=harmonics(phase,h,True)
    def add(A,offsets):
        return np.column_stack([offsets,(Y[:,:,None]*A[:,None,:2*flex]).reshape(len(t),-1),A[:,2*flex:]]) if flex else np.column_stack([offsets,A])
    X=add(W,Y)
    if meta is not None:X=np.column_stack([X,meta])
    if not derivs:return X
    derivatives=[]
    for fac in [tau*FSCALE,(tau/1000)**2]:
        A=add(D*fac[:,None],np.zeros_like(Y))
        if meta is not None:A=np.column_stack([A,np.zeros_like(meta)])
        derivatives.append(A)
    return X,derivatives

def arrays(d):
    return d.bmjd_tdb.to_numpy(),d.mag.to_numpy(),np.hypot(d.magerr.to_numpy(),.015)

def regression(X,y,e):
    b=lstsq(X/e[:,None],y/e,lapack_driver='gelsy')[0];r=y-X@b
    return float(np.sum((r/e)**2)),b,r

def fit(data,h=8,flex=2,drift=True,metadata=None,start=None,bracket=False):
    if metadata is None:metadata=[None]*len(data)
    def objective(x,gradient=True):
        f=FREF+x[0]*FSCALE;q=x[1] if drift else 0.;chi=0.;g=np.zeros(2)
        for (t,y,e),M in zip(data,metadata):
            X,D=design(t,f,q,h,flex,M,True);v,b,r=regression(X,y,e);chi+=v
            g+=np.array([-2*np.sum((r/e)*(d@b/e)) for d in D])
        return chi/1000,(g if drift else g[:1])/1000
    initial=np.array([0.,.02] if drift else [0.]) if start is None else np.asarray(start)[:2 if drift else 1]
    if bracket:
        grid=np.linspace(-2,2,41);scores=[objective([v,initial[1]] if drift else [v])[0] for v in grid];initial[0]=grid[np.argmin(scores)]
    opt=minimize(objective,initial,jac=True,method='BFGS',options={'gtol':1e-7,'maxiter':100})
    if not opt.success and np.max(abs(opt.jac))>1e-4:
        alt=minimize(lambda x:objective(x)[0],opt.x,method='Nelder-Mead',options={'xatol':1e-8,'fatol':1e-9,'maxiter':250})
        if alt.fun<opt.fun:opt=alt
    f=FREF+opt.x[0]*FSCALE;q=opt.x[1] if drift else 0.;pieces=[];n=0;k=1+int(drift)
    for (t,y,e),M in zip(data,metadata):
        X=design(t,f,q,h,flex,M);c,b,r=regression(X,y,e);pieces.append((X,b,r));n+=len(t);k+=X.shape[1]
    chi=objective(opt.x)[0]*1000
    return {'f':float(f),'q':float(q),'pdot_s_year':float(-2*q/f**2/1e6*86400*365.25),'period_d':float(1/f),'chi':chi,'bic':chi+k*np.log(n),'n':n,'k':k,'success':bool(opt.success or np.max(abs(objective(opt.x)[1]))<1e-4),'x':opt.x.tolist(),'h':h,'flex':flex},pieces

def load():
    raw=pd.read_csv(ROOT/'raw/ztf_cone.csv');data={}
    for band,oid in IDS.items():
        data[band]=convert(clean(raw[raw.oid==oid]));data[band].to_csv(OUT/f'ztf_{band}_barycentric.csv',index=False)
    return data

def main():
    data=load();out={'bands':{},'joint':{}};starttime=time.time()
    for band,d in data.items():
        models={}
        for label,h,flex,strict,meta in [('fixed8',8,0,False,False),('annual2',8,2,False,False),('strict',8,2,True,False),('harmonic4',4,0,False,False),('harmonic12',12,0,False,False),('metadata',8,2,False,True)]:
            dd=clean(d,True) if strict else d;M=None
            if meta:
                M=dd[['chi','sharp','airmass','magzp','magzprms','limitmag','clrcoeff']].to_numpy();M=np.nan_to_num((M-np.nanmedian(M,axis=0))/np.nanstd(M,axis=0))
            lin,_=fit([arrays(dd)],h,flex,False,metadata=[M],bracket=True);quad,_=fit([arrays(dd)],h,flex,True,metadata=[M],bracket=True)
            models[label]={'linear':lin,'quadratic':quad,'gain':1-quad['chi']/lin['chi'],'delta_bic':lin['bic']-quad['bic']}
        out['bands'][band]={'count':len(d),'span_d':float(np.ptp(d.bmjd_tdb)),'models':models}
        print('BAND',band,len(d),[(k,round(v['quadratic']['pdot_s_year'],6),round(v['gain'],4)) for k,v in models.items()],flush=True)
        (OUT/'timing_analysis.json').write_text(json.dumps(out,indent=2))
    for h,flex in [(4,0),(8,0),(12,0),(8,2)]:
        ds=[arrays(data[k]) for k in ['r','g']];lin,_=fit(ds,h,flex,False,bracket=True);quad,parts=fit(ds,h,flex,True,bracket=True)
        out['joint'][f'h{h}_annual{flex}']={'linear':lin,'quadratic':quad,'gain':1-quad['chi']/lin['chi'],'delta_bic':lin['bic']-quad['bic']}
        if h==8 and flex==2:
            for band,d,(X,b,r) in zip(['r','g'],[data[k] for k in ['r','g']],parts):
                t,y,e=arrays(d);ph=(quad['f']*(t-T0)+quad['q']*((t-T0)/1000)**2)%1
                pd.DataFrame({'bmjd_tdb':t,'mag':y,'error':e,'phase_quadratic':ph,'model_mag':X@b,'residual':r}).to_csv(OUT/f'{band}_joint_fit.csv',index=False)
                np.savez_compressed(OUT/f'{band}_model.npz',t=t,y=y,error=e,f=quad['f'],q=quad['q'],coeff=b,years=np.unique(np.floor((t-58119)/365.25)),h=8,flex=2)
        print('JOINT',h,flex,quad,'gain',1-quad['chi']/lin['chi'],flush=True)
    out['elapsed_s']=time.time()-starttime;(OUT/'timing_analysis.json').write_text(json.dumps(out,indent=2))

if __name__=='__main__':main()
