"""Independent TESS extraction with positive raw-flux normalization."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['OMP_NUM_THREADS']='1'
from pathlib import Path
import json,numpy as np,pandas as pd
from scipy.interpolate import BSpline
from scipy.optimize import minimize_scalar
from astropy.timeseries import LombScargle,BoxLeastSquares
from astropy.io import fits
from astropy.wcs import WCS
from astropy.time import Time
from astropy.coordinates import SkyCoord,EarthLocation
from astropy.utils import iers
import astropy.units as u
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from analyze import ROOT,OUT,T0,wave,base,linear,fit,clean,vals,plot_bins,integrated_wave
iers.conf.auto_download=False
RA=289.74395433969;DEC=44.51536706947

def basis(t,bg,spacing=3):
 labels=np.cumsum(np.r_[0,np.diff(t)>.3]);blocks=[]
 for lab in np.unique(labels):
  m=labels==lab;a,b=t[m].min(),t[m].max()
  if b-a<.7:continue
  knots=np.r_[[a]*4,np.arange(a+spacing,b,spacing),[b]*4];sub=BSpline.design_matrix(t[m],knots,3).toarray();X=np.zeros((len(t),sub.shape[1]));X[m]=sub;blocks.append(X)
 blocks.append(((bg-np.median(bg))/np.std(bg))[:,None]);return np.column_stack(blocks)

def hjd_from_btjd(btjd):
 # TIME-TIMECORR is the spacecraft TDB coordinate. Earth-centred position
 # approximates the spacecraft position to within about 1.5 light-seconds.
 loc=EarthLocation.from_geocentric(0,0,0,unit=u.m)
 coord=SkyCoord(RA*u.deg,DEC*u.deg)
 geo=Time(btjd+2457000,format='jd',scale='tdb',location=loc)
 return (geo.utc+geo.light_travel_time(coord,kind='heliocentric')).mjd

def robust_null(N,y):
 w=np.ones(len(y))
 for it in range(6):
  c,b,r=linear(N,y,1/np.sqrt(w));s=1.4826*np.median(abs(r-np.median(r)));w=5/(4+(r/s)**2)
 return w,s

def main():
 z=np.load(OUT/'r_frozen_template.npz');f1=float(z['f1']);f2=float(z['f2']);coeff=z['coeff'];out=[];fig,axs=plt.subplots(2,3,figsize=(11,6.8),layout='constrained');figp,axp=plt.subplots(3,3,figsize=(10,9),layout='constrained')
 for i,sector in enumerate([14,40,74]):
  with fits.open(ROOT/f'raw/tess_s{sector}.fits') as hd:
   d=hd[1].data;wcs=WCS(hd[2].header);xx,yy=wcs.world_to_pixel_values(RA,DEC);flux=np.array(d['FLUX'],float);err=np.array(d['FLUX_ERR'],float);btjd=np.array(d['TIME'],float)-np.array(d['TIMECORR'],float);exposure_days=float(hd[1].header['TIMEDEL']);q=d['QUALITY'];Y,X=np.indices(flux.shape[1:]);dist=np.hypot(X-xx,Y-yy);bg=np.nanmedian(flux[:,dist>4],axis=1);ok=(q==0)&np.isfinite(btjd)&np.isfinite(bg)&np.all(np.isfinite(flux[:,dist<=2]),axis=1)
  btjd,flux,err,bg=btjd[ok],flux[ok],err[ok],bg[ok];order=np.argsort(btjd);btjd,flux,err,bg=btjd[order],flux[order],err[order],bg[order];t=hjd_from_btjd(btjd);H=integrated_wave(t,f2,6,exposure_days);template=H@coeff
  for rad,spacing in [(1,3),(1.5,3),(2,3),(1.5,1.5),(1.5,6)]:
   mask=dist<=rad;raw=flux[:,mask].sum(axis=1);norm=np.median(raw);assert norm>0;v=raw/norm;ve=np.sqrt((err[:,mask]**2).sum(axis=1))/norm;B=basis(t,bg,spacing);N=np.column_stack([B,wave(t,f1,8)]);X=np.column_stack([N,template]);items={}
   for weightname,weight in [('equal',np.ones(len(t))),('student_t',robust_null(N,v)[0])]:
    ee=1/np.sqrt(weight);c0,bb0,res0=linear(N,v,ee);c,b,res=linear(X,v,ee);items[weightname]={'template_scale':float(b[-1]),'residual_reduction':1-c/c0,'rms_residual':float(np.std(res))}
    if rad==1.5 and spacing==3 and weightname=='student_t':
     np.savez_compressed(OUT/f'tess_s{sector}_test_input.npz',t=t,y=v,weights=weight,N=N,frequency=f2,coeff=coeff,exposure_days=exposure_days)
   item={'sector':sector,'n':len(t),'span_days':float(np.ptp(t)),'radius':rad,'spacing_days':spacing,'normalization_raw_positive':float(norm),'background_subtracted_median':float(np.median(raw-bg*mask.sum())),'fits':items,'target_xy':[float(xx),float(yy)]}
   if rad==1.5 and spacing==3:
    # Frequencies are searched without supplying f2 to the search grid.
    freq,pow=LombScargle(t,res0,np.sqrt(1/weight)).autopower(minimum_frequency=.05,maximum_frequency=12,samples_per_peak=12);j=np.argmax(pow);item['blind_LS']={'frequency':float(freq[j]),'period_h':float(24/freq[j])};np.savez_compressed(OUT/f'tess_s{sector}_periodogram.npz',frequency=freq,power=pow)
    periods=np.sort(1/np.linspace(.1,8,int(24*np.ptp(t)*7.9)));bls=BoxLeastSquares(t,res0,np.sqrt(1/weight));bp=bls.power(periods,[.012,.024,.048,.09],oversample=8);j=np.argmax(bp.power);item['blind_BLS']={k:float(bp[k][j]) for k in ['period','depth','duration','power','transit_time']}
    ph=((t-T0)*f2)%1;iso=v-N@b[:-1];df=pd.DataFrame({'geocentric_btjd_tdb_approx':btjd,'hmjd_approx':t,'relative_flux':v,'relative_error':ve,'background':bg,'weight':weight,'phase':ph,'secondary_template':template,'secondary_model':template*b[-1],'primary_and_trend':N@b[:-1],'secondary_isolated':iso,'residual':res});df.to_csv(OUT/f'tess_s{sector}_fit.csv',index=False)
    plot_bins(axs[0,i],ph,iso,np.sqrt(1/weight),'#286b98',bins=40);phase=np.linspace(0,1,1000);axs[0,i].plot(phase,wave(T0+phase/f2,f2,6)@coeff*b[-1],c='#a6502b',lw=1.5);axs[0,i].set_title(f'Sector {sector}; N={len(t)}');axs[0,i].set_xlabel('Phase predicted from ZTF');lim=np.quantile(iso,[.005,.995]);axs[0,i].set_ylim(*lim)
    axs[1,i].plot(freq,pow,lw=.7);axs[1,i].axvline(f2,c='#a6502b',ls='--');axs[1,i].set_xlim(0,8);axs[1,i].set_xlabel('Residual frequency (cycles/day)')
    # Per-pixel coefficients fit the full eclipse template, not just a sine.
    A=X*np.sqrt(weight)[:,None];co=np.linalg.lstsq(A,flux.reshape(len(t),-1)*np.sqrt(weight)[:,None],rcond=None)[0];sec=co[-1].reshape(flux.shape[1:]);prim=np.sqrt(np.sum(co[-17:-1]**2,axis=0)).reshape(flux.shape[1:]);mean=np.nanmedian(flux,axis=0);np.savez_compressed(OUT/f'tess_s{sector}_pixels.npz',secondary=sec,primary=prim,mean=mean,target_xy=[xx,yy]);item['secondary_peak_xy']=list(map(int,np.unravel_index(np.argmax(sec),sec.shape)))[::-1];item['primary_peak_xy']=list(map(int,np.unravel_index(np.argmax(prim),prim.shape)))[::-1]
    for j,(im,name) in enumerate([(mean,'Median flux'),(prim,'Binary amplitude'),(sec,'Secondary template')]):
     axp[i,j].imshow(im,origin='lower',cmap='magma');axp[i,j].plot(xx,yy,'+',color='cyan',ms=12);axp[i,j].add_patch(plt.Circle((xx,yy),1.5,fill=False,color='cyan',lw=.8));axp[i,j].set_title(f'S{sector}: {name}');axp[i,j].set_xlabel('Pixel column');axp[i,j].set_ylabel('Pixel row')
   out.append(item);print('TESS',sector,rad,spacing,items,item.get('blind_LS'),flush=True)
  (OUT/'tess_analysis.json').write_text(json.dumps(out,indent=2))
 axs[0,0].set_ylabel('Residual relative aperture flux');axs[1,0].set_ylabel('Lomb-Scargle power');fig.savefig(OUT/'tess_checks.png',dpi=180);figp.savefig(OUT/'tess_pixels.png',dpi=150)
if __name__=='__main__':main()
