"""Neighbour attribution, independent records, bootstrap and seasonal checks."""
from analyze import *
from astropy.coordinates import SkyCoord,EarthLocation
from astropy.time import Time
from astropy.utils import iers
import astropy.units as u

def main():
 raw=pd.read_csv(ROOT/'raw/ztf_cone.csv');r=clean(raw[raw.oid==IDS['r']]);t,y,e=vals(r);ar,Xr,br,res=fit(t,y,e);tf,yf,ef=vals(r,True);af,FX,fb,fr=fit(tf,yf,ef,ar['f1'],ar['f2']);out={'neighbors':[],'additional_records':[],'bootstrap':{},'annual':{},'prediction':{}}
 f1,f2=af['f1'],af['f2'];coeff=fb[-12:];prcoeff=fb[base(t).shape[1]:-12]
 np.savez(OUT/'r_frozen_template.npz',f1=f1,f2=f2,coeff=coeff,primary_coeff=prcoeff,t0=T0)
 for oid,d in raw.groupby('oid'):
  d=clean(d)
  if len(d)<70:continue
  sep=np.hypot((d.ra.median()-289.74395433969)*np.cos(np.deg2rad(44.51536706947)),d.dec.median()-44.51536706947)*3600;nt,ny,ne=vals(d);med=float(np.median(ny));ny=10**(-.4*(ny-18));ne=np.log(10)*.4*ny*ne;temp=wave(nt,f2,6)@coeff
  if sep<1:
   prim=wave(nt,f1,16)@prcoeff;N=np.column_stack([base(nt),prim]);label='additional_records'
  else:N=np.column_stack([base(nt),wave(nt,f1,8)]);label='neighbors'
  c0,_,_=linear(N,ny,ne);X=np.column_stack([N,temp]);c,b,rr=linear(X,ny,ne);cov=np.linalg.pinv((X/ne[:,None]).T@(X/ne[:,None]))*c/(len(nt)-X.shape[1]);z={'oid':int(oid),'filter':str(d.filtercode.iloc[0]),'separation_arcsec':float(sep),'n':len(d),'median_mag':med,'fixed_template_flux_scale':float(b[-1]),'scale_error':float(np.sqrt(cov[-1,-1])),'gain':1-c/c0,'fractional_pp_amplitude':float(b[-1]*.137975555/np.median(ny))};out[label].append(z)
  if int(oid) in [IDS['r'],766204400041088,766204400041087,766204400009637]:pd.DataFrame({'phase':((nt-T0)*f2)%1,'secondary_isolated':ny-N@b[:-1],'model':temp*b[-1],'error':ne}).to_csv(OUT/f'neighbor_{oid}_fit.csv',index=False)
 # Position responses to the complete eclipse template.
 N=np.column_stack([base(t),wave(t,f1,16)]);temp=wave(t,f2,6)@coeff;X=np.column_stack([N,temp]);out['centroids']=[]
 for axis,yy in [('ra',(r.ra.to_numpy()-289.74395433969)*np.cos(np.deg2rad(44.51536706947))*3600),('dec',(r.dec.to_numpy()-44.51536706947)*3600)]:
  c,b,rr=linear(X,yy,np.ones(len(t)));cov=np.linalg.pinv(X.T@X)*c/(len(t)-X.shape[1]);out['centroids'].append({'coordinate':axis,'shift_per_unit_template_arcsec':float(b[-1]),'scale_error':float(np.sqrt(cov[-1,-1])),'pp_shift_arcsec':float(abs(b[-1])*.137975555)})
 # Vary the primary waveform independently in each observing year.
 for band in ['r','g']:
  d=clean(raw[raw.oid==IDS[band]]);bt,by,be=vals(d);out['annual'][band]=fit(bt,by,be,ar['f1'],ar['f2'],h1=8,h2=6,seasonal=True)[0]
  mask=bt<T0;early,XX,bb,rr=fit(bt[mask],by[mask],be[mask],ar['f1'],ar['f2']);lateN=np.column_stack([base(bt[~mask]),wave(bt[~mask],early['f1'],16)]);template=wave(bt[~mask],early['f2'],6)@bb[-12:];c0,_,_=linear(lateN,by[~mask],be[~mask]);c,_,_=linear(lateN,by[~mask]-template,be[~mask]);out['prediction'][band]={'n':int((~mask).sum()),'gain_with_early_frequency_phase_amplitude_fixed':1-c/c0,'early_period_h':early['p2_h']}
  rng=np.random.default_rng(7718 if band=='r' else 98127);groups=[np.where(np.floor(bt)==n)[0] for n in np.unique(np.floor(bt))];boot=[];count=300 if band=='r' else 200
  for j in range(count):
   ix=np.concatenate([groups[k] for k in rng.integers(0,len(groups),len(groups))]);a,_,_,_=fit(bt[ix],by[ix],be[ix],ar['f1'],ar['f2']);boot.append([a['p1_h'],a['p2_h'],int(a['converged'])])
  arr=np.array(boot);pd.DataFrame(arr,columns=['p1_h','p2_h','converged']).to_csv(OUT/f'{band}_night_bootstrap.csv',index=False);out['bootstrap'][band]={'count':count,'converged':int(arr[:,2].sum()),'period_h_std':float(np.std(arr[:,1],ddof=1)),'period_h_95':np.quantile(arr[:,1],[.025,.975]).tolist()};print(band,'bootstrap',out['bootstrap'][band],flush=True)
  (OUT/'additional_checks.json').write_text(json.dumps(out,indent=2))
 (OUT/'additional_checks.json').write_text(json.dumps(out,indent=2))
if __name__=='__main__':main()
