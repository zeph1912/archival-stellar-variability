"""Survey cross-checks, independent residual searches, and source attribution."""
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
from pathlib import Path
import json,numpy as np,pandas as pd
from scipy.optimize import minimize_scalar
from astropy.coordinates import SkyCoord,EarthLocation
from astropy.time import Time
from astropy.utils import iers
from astropy.timeseries import LombScargle
from astropy.io import fits
from astropy.wcs import WCS
import astropy.units as u
from analysis import ROOT,OLD,OUT,TARGETS,T0,wave,years,ls,refine,clean,arrays,tess_basis
from coherence import block_test
iers.conf.auto_download=False

def main():
 out=[]
 for spec in TARGETS:
  oid=spec['oid'];raw=pd.read_csv(OLD/f'{oid}/ztf_cone.csv');d=clean(raw[raw.oid==oid]);t,y,e=arrays(d);f1,f2=spec['f1'],spec['f2'];row={'oid':oid}
  # Search g residuals without supplying the secondary frequency to the grid.
  g=clean(raw[raw.oid==spec['gid']]);gt,gy,ge=arrays(g);B=years(gt);step=1/np.ptp(gt)
  z=minimize_scalar(lambda f:ls(np.column_stack([B,wave(gt,f,4)]),gy,ge)[0],bounds=(f1/2-.25*step,f1/2+.25*step),method='bounded',options={'xatol':1e-12})
  N=np.column_stack([B,wave(gt,z.x,4)]);_,_,res=ls(N,gy,ge);freq,power=LombScargle(gt,res,np.hypot(ge,.015)).autopower(minimum_frequency=.05,maximum_frequency=40,samples_per_peak=8);best=freq[np.argmax(power)];df=freq[1]-freq[0]
  fit=minimize_scalar(lambda f:ls(np.column_stack([N,wave(gt,f)]),gy,ge)[0],bounds=(best-df,best+df),method='bounded',options={'xatol':1e-12})
  row['g_blind_frequency']=fit.x;row['g_blind_period_hours']=24/fit.x
  # Refit the pre-2022 data and carry the secondary coefficients into later r.
  m=t<T0;a,X,b,r=refine(t[m],y[m],e[m],f1,f2);N=np.column_stack([years(t[~m]),wave(t[~m],a['f1'],2)]);c0,_,_=ls(N,y[~m],e[~m]);c,_,_=ls(N,y[~m]-wave(t[~m],a['f2'])@b[-2:],e[~m]);row['later_r']={'n':int((~m).sum()),'gain_fixed_secondary':1-c/c0,'early_f1':a['f1'],'early_f2':a['f2']}
  v=block_test(t[~m],y[~m],e[~m],N,a['f2'],90,200000,coeff=b[-2:],seed=304);row['later_r']['phase_blocks_90d']=v
  GN=np.column_stack([years(gt),wave(gt,f1/2,4)]);row['g_phase_blocks_90d']=block_test(gt,gy,ge,GN,a['f2'],90,1000000,seed=182711)
  # PS1 fluxes and times retain the archive's original convention in data/ps1.
  p=pd.read_csv(OLD/f'{oid}/ps1_detections.csv');q=(p.psfFlux>0)&(p.psfFluxErr>0)&(p.psfQfPerfect>.85)&(p.psfChiSq<3)&(p.psfFlux/p.psfFluxErr>10);p=p[q].copy()
  loc=EarthLocation.from_geodetic(-156.257*u.deg,20.708*u.deg,3055*u.m);coord=SkyCoord(spec['ra']*u.deg,spec['dec']*u.deg);tt=Time(p.obsTime.to_numpy(),format='mjd',scale='tai',location=loc).utc;pt=(tt+tt.light_travel_time(coord,kind='heliocentric')).mjd;py=-2.5*np.log10(p.psfFlux.to_numpy()/3631);pe=2.5/np.log(10)*p.psfFluxErr.to_numpy()/p.psfFlux.to_numpy();PB=np.column_stack([p.filterID.to_numpy()==k for k in sorted(p.filterID.unique())]);S=wave(pt,f1,2);PN=np.column_stack([PB]+[S*PB[:,i,None] for i in range(PB.shape[1])]);PX=np.column_stack([PN,wave(pt,f2)]);c0,_,_=ls(PN,py,pe);c,b,r=ls(PX,py,pe)
  row['ps1']={'n':len(pt),'gain':1-c/c0,'amplitude':2*np.hypot(*b[-2:]),'phase_block_tests':[block_test(pt,py,pe,PN,f2,days,200000,seed=33210+days) for days in [30,90]]}
  pd.DataFrame({'hmjd':pt,'filter_id':p.filterID,'mag_ab':py,'magerr':pe,'secondary_phase':((pt-T0)*f2)%1,'primary_and_mean':PN@b[:-2],'secondary_model':wave(pt,f2)@b[-2:],'secondary_isolated':py-PN@b[:-2],'residual':r}).to_csv(OUT/f'{oid}_ps1_fit.csv',index=False)
  row['neighbours']=[]
  for noid,nd in raw.groupby('oid'):
   sep=np.hypot((nd.ra.median()-spec['ra'])*np.cos(np.deg2rad(spec['dec'])),nd.dec.median()-spec['dec'])*3600
   if sep<2:continue
   nd=clean(nd)
   if len(nd)<40:continue
   nt,ny,ne=arrays(nd);N=np.column_stack([years(nt),wave(nt,f1,2)]);c0,_,_=ls(N,ny,ne);c,b,r=ls(np.column_stack([N,wave(nt,f2)]),ny,ne);row['neighbours'].append(dict(oid=int(noid),separation_arcsec=sep,n=len(nt),gain=1-c/c0,amplitude=2*np.hypot(*b[-2:])))
  centroid=[]
  for vals in [(d.ra.to_numpy()-spec['ra'])*np.cos(np.deg2rad(spec['dec']))*3600,(d.dec.to_numpy()-spec['dec'])*3600]:
   X=np.column_stack([years(t),wave(t,f1,2),wave(t,f2)]);c,b,r=ls(X,vals,np.ones(len(t)));centroid.append(2*np.hypot(*b[-2:]))
  row['centroid_amplitude_arcsec']=centroid;row['tess']=[]
  for p in sorted((OLD/str(oid)).glob('tess_s*.fits')):
   sector=int(p.stem.split('_s')[-1]);d=pd.read_csv(OUT/f'{oid}_tess_s{sector}_fit.csv');tt=d.btjd.to_numpy();bg=d.background.to_numpy();N=np.column_stack([tess_basis(tt,bg),wave(tt,f1,2)]);item={'sector':sector,'phase_tests':[]}
   if oid==658204100013603:
    item['phase_tests']=[block_test(tt,d.relative_flux.to_numpy(),np.ones(len(tt)),N,f2,days,200000,seed=290030+sector+days) for days in [1,2]]
   with fits.open(p) as hd:
    dat=hd[1].data;w=WCS(hd[2].header);x,y0=w.world_to_pixel_values(spec['ra'],spec['dec']);flux=dat['FLUX'].astype(float);time=dat['TIME'];yy,xx=np.indices(flux.shape[1:]);dist=np.hypot(xx-x,yy-y0);back=np.nanmedian(flux[:,dist>4],axis=1);ok=(dat['QUALITY']==0)&np.isfinite(time)&np.isfinite(back)&np.all(np.isfinite(flux[:,dist<=2]),axis=1);flux=flux[ok];order=np.argsort(time[ok]);flux=flux[order];X=np.column_stack([N,wave(tt,f2)]);co=np.linalg.lstsq(X,flux.reshape(len(tt),-1),rcond=None)[0];amp1=np.hypot(co[-6],co[-5]).reshape(flux.shape[1:]);amp2=np.hypot(co[-2],co[-1]).reshape(flux.shape[1:]);np.savez_compressed(OUT/f'{oid}_tess_s{sector}_pixels.npz',primary=amp1,secondary=amp2,mean=np.nanmedian(flux,axis=0),target_xy=[x,y0]);item.update(target_xy=[x,y0],primary_peak_xy=list(map(int,np.unravel_index(np.argmax(amp1),amp1.shape)))[::-1],secondary_peak_xy=list(map(int,np.unravel_index(np.argmax(amp2),amp2.shape)))[::-1])
   row['tess'].append(item)
  out.append(row);(OUT/'diagnostics.json').write_text(json.dumps(out,indent=2,default=lambda x:x.tolist() if hasattr(x,"tolist") else x.item()));print(oid,'diagnostics complete',flush=True)
if __name__=='__main__':main()
