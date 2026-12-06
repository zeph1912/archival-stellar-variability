"""Independent re-fit and model-sensitivity checks for the two secondary periods."""
from pathlib import Path
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
import json,numpy as np,pandas as pd
from scipy.optimize import minimize
from astropy.timeseries import LombScargle
from astropy.io import fits
from astropy.wcs import WCS
from scipy.interpolate import BSpline
ROOT=Path(__file__).resolve().parents[1]
OLD=ROOT/'data'
OUT=Path(os.environ.get('ZTF_RESULTS', str(ROOT/'output/results')));OUT.mkdir(parents=True,exist_ok=True)
TARGETS=[dict(oid=766204400015360,gid=766104400011177,ra=289.482269,dec=44.299900,f1=13.330759364187273,f2=17.202708561493697),dict(oid=658204100013603,gid=658104100010345,ra=75.213593,dec=30.607485,f1=1.7809969379427608,f2=1.8439633941809244)]
T0=59580.
def wave(t,f,h=1):
 p=2*np.pi*(np.asarray(t)-T0)*f
 return np.column_stack([q(k*p) for k in range(1,h+1) for q in (np.sin,np.cos)])
def years(t):
 lab=np.floor((t-58119)/365.25);return np.column_stack([lab==x for x in np.unique(lab)]).astype(float)
def ls(X,y,e):
 w=1/np.sqrt(e*e+.015**2);A=X*w[:,None];v=y*w;b=np.linalg.lstsq(A,v,rcond=None)[0];r=y-X@b;c=float(np.sum((r*w)**2));return c,b,r

def refine(t,y,e,f1,f2,h=2,B=None,seasonal=False):
 if B is None:B=years(t)
 scale=1/np.ptp(t)
 def mat(a):
  W=wave(t,a[0],h)
  N=np.column_stack([B]+[W*B[:,i,None] for i in range(B.shape[1])]) if seasonal else np.column_stack([B,W])
  return np.column_stack([N,wave(t,a[1])])
 def loss(x):return ls(mat([f1+x[0]*scale,f2+x[1]*scale]),y,e)[0]
 z=minimize(loss,[0,0],method='Nelder-Mead',options={'xatol':1e-7,'fatol':1e-8,'maxiter':500});f=np.array([f1,f2])+z.x*scale;X=mat(f);c,b,r=ls(X,y,e);c0,_,_=ls(X[:,:-2],y,e)
 return dict(f1=f[0],f2=f[1],p1_hours=24/f[0],p2_hours=24/f[1],chi=c,gain=1-c/c0,secondary_amplitude=2*np.hypot(*b[-2:]),converged=bool(z.success)),X,b,r

def clean(d):
 return d[(d.catflags==0)&(d.magerr>0)&(d.magerr<.15)&np.isfinite(d.hjd)&np.isfinite(d.mag)].sort_values('hjd').drop_duplicates('hjd').copy()
def arrays(d):return d.hjd.to_numpy()-2400000.5,d.mag.to_numpy(),d.magerr.to_numpy()
def tess_basis(t,bg,spacing=3):
 labels=np.cumsum(np.r_[0,np.diff(t)>.3]);blocks=[]
 for lab in np.unique(labels):
  m=labels==lab;a,b=t[m].min(),t[m].max()
  if b-a<1:continue
  knots=np.r_[[a]*4,np.arange(a+spacing,b,spacing),[b]*4];sub=BSpline.design_matrix(t[m],knots,3).toarray();X=np.zeros((len(t),sub.shape[1]));X[m]=sub;blocks.append(X)
 blocks.append(((bg-np.median(bg))/np.std(bg))[:,None]);return np.column_stack(blocks)

def main():
 out=[]
 for spec in TARGETS:
  oid=spec['oid'];raw=pd.read_csv(OLD/f'{oid}/ztf_cone.csv');row={'oid':oid,'bands':{},'seasons':[],'quality':{},'tess':[]}
  for band,key in [('r','oid'),('g','gid')]:
   d=clean(raw[raw.oid==spec[key]]);t,y,e=arrays(d)
   full,X,b,r=refine(t,y,e,spec['f1'],spec['f2']);full.update(n=len(t),span_days=np.ptp(t),first_hmjd=t.min(),last_hmjd=t.max(),mean_mag=np.median(y))
   primary=np.column_stack([years(t),wave(t,full['f1'],2)]);c,b0,res=ls(primary,y,e)
   ff,pow=LombScargle(t,res,np.hypot(e,.015)).autopower(minimum_frequency=.05,maximum_frequency=40,samples_per_peak=8)
   im=np.argmax(pow);full['blind_residual_peak']=float(ff[im]);full['blind_power']=float(pow[im]);full['power_at_secondary']=float(LombScargle(t,res,np.hypot(e,.015)).power(full['f2']))
   alt,_,_,_=refine(t,y,e,*[full[k] for k in ('f1','f2')],seasonal=True);full['annual_primary_model']=alt
   for h in [4,6,8]:
    alt,_,_,_=refine(t,y,e,full['f1'],full['f2'],h=h);full[f'primary_harmonics_{h}']=alt
   alias=[]
   for delta in [-2.0054758,-2,-1.0027379,-1,1,1.0027379,2,2.0054758]:
    f=abs(full['f2']+delta);a,_,_,_=refine(t,y,e,full['f1'],f);alias.append({'offset_per_day':delta,'fitted_f2':a['f2'],'delta_chi_from_best':a['chi']-full['chi']})
   full['daily_aliases']=alias;row['bands'][band]=full
   pd.DataFrame({'hmjd':t,'mag':y,'magerr':e,'phase_primary':((t-T0)*full['f1'])%1,'phase_secondary':((t-T0)*full['f2'])%1,'primary_and_mean':X[:,:-2]@b[:-2],'secondary_model':X[:,-2:]@b[-2:],'secondary_isolated':y-X[:,:-2]@b[:-2],'residual':r}).to_csv(OUT/f'{oid}_{band}_fit.csv',index=False)
   np.savez_compressed(OUT/f'{oid}_{band}_periodogram.npz',frequency=ff,power=pow)
   # Annual coefficients, with both frequencies fixed to the full r solution.
   for lab in np.unique(np.floor((t-58119)/365.25)):
    m=np.floor((t-58119)/365.25)==lab
    if m.sum()<20:continue
    xx=np.column_stack([np.ones(m.sum()),wave(t[m],spec['f1'],2),wave(t[m],spec['f2'])]);c,bb,rr=ls(xx,y[m],e[m]);cov=np.linalg.pinv((xx/np.hypot(e[m],.015)[:,None]).T@(xx/np.hypot(e[m],.015)[:,None]));s,co=bb[-2:];amp=2*np.hypot(s,co);v=np.array([co,-s])/(s*s+co*co)/(2*np.pi);phase_err=np.sqrt(v@cov[-2:,-2:]@v)
    row['seasons'].append(dict(band=band,season=int(lab),n=int(m.sum()),mid_hmjd=float(np.mean(t[m])),amplitude=amp,phase_cycles=float(np.arctan2(co,s)/(2*np.pi)),phase_error=phase_err))
  d=clean(raw[raw.oid==oid]);t,y,e=arrays(d)
  for label,mask in [('strict',(d.chi<1.5)&(abs(d.sharp)<.2)&(d.airmass<1.5)&(d.magerr<.08)),('after_2018',t>58500)]:
   a,_,_,_=refine(t[mask],y[mask],e[mask],spec['f1'],spec['f2']);a['n']=int(np.sum(mask));row['quality'][label]=a
  nuisance=d[['chi','sharp','airmass','magzp','magzprms','limitmag','clrcoeff']].to_numpy();nuisance=np.nan_to_num((nuisance-np.nanmedian(nuisance,axis=0))/np.nanstd(nuisance,axis=0));B=np.column_stack([years(t),nuisance]);a,_,_,_=refine(t,y,e,spec['f1'],spec['f2'],B=B);row['quality']['calibration_regression']=a
  # Local night bootstrap includes intra-night correlations.
  nights=np.unique(np.floor(t));groups=[np.where(np.floor(t)==k)[0] for k in nights];rng=np.random.default_rng(20261030);boot=[]
  for i in range(400):
   ix=np.concatenate([groups[k] for k in rng.integers(0,len(groups),len(groups))]);a,_,_,_=refine(t[ix],y[ix],e[ix],spec['f1'],spec['f2']);boot.append([a['f1'],a['f2'],a['converged']])
  boot=np.array(boot);pd.DataFrame(boot,columns=['f1','f2','converged']).to_csv(OUT/f'{oid}_night_bootstrap.csv',index=False);row['bootstrap']={'n':400,'converged':int(boot[:,2].sum()),'period2_std_hours':float(np.std(24/boot[:,1],ddof=1)),'period2_95_hours':np.percentile(24/boot[:,1],[2.5,97.5]).tolist()}
  for p in sorted((OLD/str(oid)).glob('tess_s*.fits')):
   sector=int(p.stem.split('_s')[-1])
   with fits.open(p) as hd:
    dat=hd[1].data;w=WCS(hd[2].header);x,y0=w.world_to_pixel_values(spec['ra'],spec['dec']);flux=dat['FLUX'].astype(float);ferr=dat['FLUX_ERR'].astype(float);tt=dat['TIME'].astype(float);q=dat['QUALITY'];yy,xx=np.indices(flux.shape[1:]);dist=np.hypot(xx-x,yy-y0);bg=np.nanmedian(flux[:,dist>4],axis=1);ok=(q==0)&np.isfinite(tt)&np.isfinite(bg)&np.all(np.isfinite(flux[:,dist<=2]),axis=1)
   tt,flux,ferr,bg=tt[ok],flux[ok],ferr[ok],bg[ok];ix=np.argsort(tt);tt,flux,ferr,bg=tt[ix],flux[ix],ferr[ix],bg[ix]
   for rad in [1.,1.5,2.]:
    mask=dist<=rad;yy=flux[:,mask].sum(axis=1)-bg*mask.sum();norm=np.median(yy);yy/=norm;ee=np.sqrt((ferr[:,mask]**2).sum(axis=1))/norm
    for spacing in ([1.5,3.,6.] if rad==1.5 else [3.]):
     B=tess_basis(tt,bg,spacing);X1=np.column_stack([B,wave(tt,spec['f1'],2)]);X2=np.column_stack([X1,wave(tt,spec['f2'])]);unit=np.ones(len(tt));c1,_,res1=ls(X1,yy,unit);c,bb,res=ls(X2,yy,unit)
     f,power=LombScargle(tt,res1).autopower(minimum_frequency=.1,maximum_frequency=min(40,.49/np.median(np.diff(tt))),samples_per_peak=10);best=float(f[np.argmax(power)])
     a,_,_,_=refine(tt,yy,unit,spec['f1'],spec['f2'],B=B)
     row['tess'].append(dict(sector=sector,radius=rad,spline_spacing_days=spacing,n=len(tt),span_days=np.ptp(tt),blind_secondary=best,fixed_gain=1-c/c1,amplitude_fraction=2*np.hypot(*bb[-2:]),free_fit=a))
     if rad==1.5 and spacing==3.:
      pd.DataFrame({'btjd':tt,'relative_flux':yy,'relative_error':ee,'background':bg,'secondary_phase':((tt-T0)*spec['f2'])%1,'primary_and_trend':X1@bb[:-2],'secondary_model':X2[:,-2:]@bb[-2:],'secondary_isolated':yy-X1@bb[:-2],'residual':res}).to_csv(OUT/f'{oid}_tess_s{sector}_fit.csv',index=False);np.savez_compressed(OUT/f'{oid}_tess_s{sector}_periodogram.npz',frequency=f,power=power)
  out.append(row);(OUT/'reanalysis.json').write_text(json.dumps(out,indent=2));print(oid,'DONE',json.dumps({'bands':{k:{a:v[a] for a in ['n','p2_hours','gain','blind_residual_peak']} for k,v in row['bands'].items()},'bootstrap':row['bootstrap']}),flush=True)
if __name__=='__main__':main()
