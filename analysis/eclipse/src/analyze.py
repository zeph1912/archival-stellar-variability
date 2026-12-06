"""Independent two-period analysis of ZTF 766204400044402."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['OMP_NUM_THREADS']='1'
from pathlib import Path
import json,numpy as np,pandas as pd
from scipy.optimize import minimize,minimize_scalar
from astropy.timeseries import LombScargle,BoxLeastSquares
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'results';T0=59580.;F1=1/0.2897476;F2=24/14.70755
IDS={'r':766204400044402,'g':766104400026257,'i':766304400049467}
def wave(t,f,h):
 a=2*np.pi*(np.asarray(t)-T0)*f
 return np.column_stack([u(k*a) for k in range(1,h+1) for u in (np.sin,np.cos)])
def integrated_wave(t,f,h,exposure_days):
 return wave(t,f,h)*np.repeat(np.sinc(np.arange(1,h+1)*f*float(exposure_days)),2)

def base(t,sidereal=True):
 year=np.floor((np.asarray(t)-58119)/365.25);b=np.column_stack([year==v for v in np.unique(year)]).astype(float)
 return np.column_stack([b,wave(t,1.00273790935,2)]) if sidereal else b

def clean(d):return d[(d.catflags==0)&(d.magerr>0)&(d.magerr<.15)&np.isfinite(d.hjd)&np.isfinite(d.mag)].sort_values('hjd').drop_duplicates('hjd').copy()
def vals(d,flux=False):
 t=d.hjd.to_numpy()-2400000.5;y=d.mag.to_numpy();e=np.hypot(d.magerr.to_numpy(),.015)
 if flux:
  y=10**(-.4*(y-np.median(y)));e=np.log(10)*.4*y*e
 return t,y,e

def linear(X,y,e):
 A=X/e[:,None];v=y/e;b=np.linalg.lstsq(A,v,rcond=None)[0];r=y-X@b;chi=float(np.sum((r/e)**2));return chi,b,r

def fit(t,y,e,f1=F1,f2=F2,h1=16,h2=6,B=None,seasonal=False,refine=True):
 if B is None:B=base(t)
 Y=base(t,False)
 def design(f):
  W=wave(t,f[0],h1)
  N=np.column_stack([B]+[W*Y[:,i,None] for i in range(Y.shape[1])]) if seasonal else np.column_stack([B,W])
  return np.column_stack([N,wave(t,f[1],h2)]) if h2 else N
 scale=1/max(np.ptp(t),1)
 z=minimize(lambda x:linear(design(np.array([f1,f2])+x*scale),y,e)[0],[0,0],method='Nelder-Mead',options={'maxiter':400,'xatol':1e-7,'fatol':1e-7}) if refine else None
 ff=np.array([f1,f2])+(z.x*scale if refine else 0);X=design(ff);c,b,r=linear(X,y,e);c0=linear(X[:,:-2*h2],y,e)[0] if h2 else c
 amp=float(np.ptp(wave(np.linspace(T0,T0+1/ff[1],2000),ff[1],h2)@b[-2*h2:])) if h2 else 0
 return dict(f1=float(ff[0]),f2=float(ff[1]),p1_h=float(24/ff[0]),p2_h=float(24/ff[1]),chi=c,chi_null=c0,gain=1-c/c0,amplitude=amp,n=len(t),k=X.shape[1]+(2 if refine else 0),bic=c+(X.shape[1]+(2 if refine else 0))*np.log(len(t)),converged=bool(z.success) if refine else True),X,b,r

def plot_bins(ax,phase,y,e,color,label=None,bins=40):
 ax.scatter(phase,y,s=5,c=color,alpha=.16,rasterized=True)
 for k in range(bins):
  m=(phase>=k/bins)&(phase<(k+1)/bins)
  if m.sum()<2:continue
  w=1/e[m]**2;mean=np.average(y[m],weights=w);err=np.sqrt(np.average((y[m]-mean)**2,weights=w)/m.sum());ax.errorbar((k+.5)/bins,mean,yerr=err,fmt='o',ms=3,color=color)
 ax.set_xlim(0,1)

def main():
 raw=pd.read_csv(ROOT/'raw/ztf_cone.csv');summary={};fig,ax=plt.subplots(2,3,figsize=(11,6.7),layout='constrained');rgref=None
 for i,band in enumerate(['r','g','i']):
  d=clean(raw[raw.oid==IDS[band]]);t,y,e=vals(d)
  a,X,b,res=fit(t,y,e,h1=16 if band!='i' else 8,h2=6);a['baseline_days']=float(np.ptp(t));a['median_mag']=float(np.median(y));a['harmonics']=[]
  if band=='r':rgref=a
  for h1,h2 in ([(8,2),(8,4),(8,6),(12,6),(16,1),(16,2),(16,3),(16,4),(24,6)] if band!='i' else []):
   z,_,_,_=fit(t,y,e,a['f1'],a['f2'],h1=h1,h2=h2);a['harmonics'].append(dict(primary_order=h1,secondary_order=h2,**z))
  # Search the residuals after fitting only the previously catalogued binary.
  step=1/np.ptp(t);N=base(t);z=minimize_scalar(lambda f:linear(np.column_stack([N,wave(t,f,16 if band!='i' else 8)]),y,e)[0],bounds=(a['f1']-.4*step,a['f1']+.4*step),method='bounded',options={'xatol':1e-12});XN=np.column_stack([N,wave(t,z.x,16 if band!='i' else 8)]);c0,b0,rr=linear(XN,y,e)
  freq,pow=LombScargle(t,rr,e).autopower(minimum_frequency=.05,maximum_frequency=20,samples_per_peak=8);j=np.argmax(pow);a['blind_LS']={'frequency':float(freq[j]),'period_h':float(24/freq[j]),'power':float(pow[j])};np.savez_compressed(OUT/f'{band}_periodogram.npz',frequency=freq,power=pow)
  if band in ['r','g']:
   # Box search treats positive magnitude residuals as eclipses.
   ff=np.linspace(.05,8,round(8*np.ptp(t)*7.95));periods=np.sort(1/ff);bls=BoxLeastSquares(t,-rr,e);bb=bls.power(periods,[.012,.024,.048,.09],oversample=5);j=np.argmax(bb.power);a['blind_BLS']={k:float(bb[k][j]) for k in ['period','power','depth','duration','transit_time','depth_snr']};np.savez_compressed(OUT/f'{band}_bls.npz',period=bb.period,power=bb.power)
  for name,mask in [('strict',(d.chi<1.5)&(abs(d.sharp)<.2)&(d.airmass<1.5)&(d.magerr<.08)),('early',t<T0),('late',t>=T0)]:
   if mask.sum()>80:a[name]=fit(t[mask],y[mask],e[mask],a['f1'],a['f2'],h1=16 if band!='i' else 6,h2=6)[0]
  nuisance=d[['chi','sharp','airmass','magzp','magzprms','limitmag','clrcoeff']].to_numpy();nuisance=np.nan_to_num((nuisance-np.nanmedian(nuisance,axis=0))/np.nanstd(nuisance,axis=0));a['metadata']=fit(t,y,e,a['f1'],a['f2'],h1=16 if band!='i' else 8,h2=6,B=np.column_stack([base(t),nuisance]))[0]
  tf,yf,ef=vals(d,True);fa,FX,fb,fr=fit(tf,yf,ef,a['f1'],a['f2'],h1=16 if band!='i' else 8,h2=6);a['flux_fit']=fa
  if band=='r':np.savez(OUT/'r_frozen_template.npz',f1=fa['f1'],f2=fa['f2'],coeff=fb[-12:],t0=T0)
  a['coeff_secondary_mag']=b[-12:].tolist();a['coeff_secondary_flux']=fb[-12:].tolist();a['aliases']=[]
  if band!='i':
   for delta in [-2.0054758,-2,-1.0027379,-1,1,1.0027379,2,2.0054758]:
    z,_,_,_=fit(t,y,e,a['f1'],abs(a['f2']+delta));a['aliases'].append({'offset':delta,'period_h':z['p2_h'],'delta_chi':z['chi']-a['chi']})
   # Compare a doubled recurrence at the same maximum Fourier frequency.
   twice=fit(t,y,e,a['f1'],a['f2']/2,h1=16,h2=12)[0];a['double_period']=twice
  iso=y-X[:,:-12]@b[:-12];ph=((t-T0)*a['f2'])%1
  pd.DataFrame({'hmjd':t,'mag':y,'error':e,'secondary_phase':ph,'secondary_isolated':iso,'secondary_model':X[:,-12:]@b[-12:],'primary_and_mean':X[:,:-12]@b[:-12],'residual':res}).to_csv(OUT/f'{band}_fit.csv',index=False)
  plot_bins(ax[0,i],((t-T0)*a['f1'])%1,y-X[:,-12:]@b[-12:]-X[:,:base(t).shape[1]]@b[:base(t).shape[1]],e,['#b65243','#2b8274','#735ba2'][i]);ax[0,i].set_title(f'{band}: known binary, N={len(t)}');ax[0,i].set_xlabel('Binary phase');ax[0,i].invert_yaxis()
  plot_bins(ax[1,i],ph,iso,e,['#b65243','#2b8274','#735ba2'][i]);phase=np.linspace(0,1,1000);ax[1,i].plot(phase,wave(T0+phase/a['f2'],a['f2'],6)@b[-12:],'k',lw=1);ax[1,i].set_title(f'{band}: secondary {a["p2_h"]:.6f} h');ax[1,i].set_xlabel('Secondary phase');ax[1,i].invert_yaxis()
  summary[band]=a;(OUT/'ztf_analysis.json').write_text(json.dumps(summary,indent=2));print(band,{k:a[k] for k in ['n','p1_h','p2_h','gain','amplitude','blind_LS']},flush=True)
 ax[0,0].set_ylabel('Binary residual magnitude');ax[1,0].set_ylabel('Secondary residual magnitude');fig.savefig(OUT/'ztf_phase_curves.png',dpi=180);plt.close(fig)
if __name__=='__main__':main()
