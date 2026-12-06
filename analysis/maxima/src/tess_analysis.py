"""Independent TESS epochs: matched exposure, shape and pixel checks."""
from common import *
from scipy.interpolate import BSpline
from scipy.linalg import block_diag
from scipy.stats import t as student_t
from astropy.io import fits
from astropy.wcs import WCS
from astropy.time import Time
from astropy.coordinates import SkyCoord,get_body_barycentric
from astropy.constants import c
from astropy import units as u
from astropy.utils import iers
import sys
iers.conf.auto_download=False
def load_tess(row,sec):
 path=ROOT/f'raw/tess/{row["oid"]}_s{sec}.fits'
 with fits.open(path) as hd:
  d=hd[1].data;hdr=hd[1].header;flux=d['FLUX'].astype(float);err=d['FLUX_ERR'].astype(float);quality=d['QUALITY'];cad=float(hdr['TIMEDEL']);
  tjd=d['TIME'].astype(float)+hdr['BJDREFI']+hdr.get('BJDREFF',0);tc=d['TIMECORR'].astype(float);pos=SkyCoord(hd[0].header['RA_OBJ']*u.deg,hd[0].header['DEC_OBJ']*u.deg)
  x,y=WCS(hd[2].header).world_to_pixel_values(row['ra'],row['dec']);xy=[float(x),float(y)]
 good=np.isfinite(tjd)&np.isfinite(tc);t=np.full(len(tjd),np.nan);tt=Time(tjd[good]-tc[good],format='jd',scale='tdb');earth=get_body_barycentric('earth',tt)
 delay=(earth.xyz.T@pos.cartesian.xyz/c).to_value(u.day);bjd=tjd[good]-tc[good]+delay;bt=Time(bjd,format='jd',scale='tdb');sun=get_body_barycentric('sun',bt)
 t[good]=bt.utc.jd-2400000.5-(sun.xyz.T@pos.cartesian.xyz/c).to_value(u.day)
 iy,ix=np.indices(flux.shape[1:]);dist=np.hypot(ix-x,iy-y)
 valid=np.isfinite(flux)&np.isfinite(err)&(err>0);outer=dist>4
 with np.errstate(all='ignore'):bg=np.nanmedian(np.where(valid[:,outer],flux[:,outer],np.nan),axis=1)
 ok=(quality==0)&np.isfinite(t)&np.isfinite(bg)&np.all(valid[:,dist<=2],axis=1)&(np.sum(valid[:,outer],axis=1)>=10)
 order=np.argsort(t[ok]);t,flux,err,bg=t[ok][order],flux[ok][order],err[ok][order],bg[ok][order]
 assert len(t)>=200 and np.ptp(t)>=10,'Insufficient valid TESS cadences'
 n=int(round((1800/86400)/cad));assert n>=1 and abs(n*cad-1800/86400)<1e-6
 if n>1:
  seg=np.cumsum(np.r_[0,np.diff(t)>1.1*cad]);groups=[]
  for k in np.unique(seg):
   ix=np.flatnonzero(seg==k);m=len(ix)//n
   if m:groups.extend(ix[:m*n].reshape(m,n))
  ix=np.array(groups);t=t[ix].mean(axis=1);flux=flux[ix].mean(axis=1);err=np.sqrt(np.sum(err[ix]**2,axis=1))/n;bg=bg[ix].mean(axis=1);cad*=n
 assert len(t)>=200
 return dict(t=t,flux=flux,err=err,bg=bg,dist=dist,xy=xy,cad=cad,raw_valid_n=int(ok.sum()),n=len(t),start_utc=Time(t.min(),format='mjd',scale='utc').isot[:10],end_utc=Time(t.max(),format='mjd',scale='utc').isot[:10])
def nuisance(t,bg):
 labels=np.cumsum(np.r_[0,np.diff(t)>.3]);blocks=[]
 for lab in np.unique(labels):
  m=labels==lab;a,b=t[m].min(),t[m].max()
  if b-a<1:blocks.append(m[:,None].astype(float));continue
  knots=np.r_[[a]*4,np.arange(a+3,b,3),[b]*4];bb=BSpline.design_matrix(t[m],knots,3).toarray();z=np.zeros((len(t),bb.shape[1]));z[m]=bb;blocks.append(z)
 if np.std(bg)>0:blocks.append(((bg-np.median(bg))/np.std(bg))[:,None])
 return np.column_stack(blocks)
def hvector(ph,h,row,cad,tmean):
 freq=row['f']+2*row['q']*(tmean-T0)/1e6
 return harmonics(np.asarray(ph),h)*np.repeat(np.sinc(np.arange(1,h+1)*freq*cad),2)
def ratio_grad(b,cv):
 bh=b[-len(cv):];amp=np.hypot(bh[2],bh[3]);delta=float(cv@bh);value=-delta/amp;grad=-cv/amp;grad=grad.copy();grad[2:4]+=delta*bh[2:4]/amp**3
 return float(value),np.r_[np.zeros(len(b)-len(cv)),grad]
def fit_tess(dat,row,centres,rad=1.5,h=8):
 t,flux,err,bg,dist,cad=[dat[k] for k in ['t','flux','err','bg','dist','cad']];mask=dist<=rad;raw=flux[:,mask].sum(axis=1)-bg*mask.sum();scale=max(abs(np.median(raw)),np.std(raw),1e-8);y=raw/scale;e=np.sqrt(np.sum(err[:,mask]**2,axis=1))/scale
 N=nuisance(t,bg);ph=phase(t,row);H=hvector(ph,h,row,cad,np.mean(t));fit=wls(np.c_[N,H],y,e,t,'tess',(.5,1,2))
 # Evaluate intrinsic fitted peaks; exposure integration remains in the likelihood.
 cv=harmonics(centres[0]+np.linspace(-.025,.025,41),h).mean(axis=0)-harmonics(centres[1]+np.linspace(-.025,.025,41),h).mean(axis=0)
 value,grad=ratio_grad(fit['b'],cv);se=max(np.sqrt(max(0,grad@cov@grad)) for cov in fit['covs'].values());bh=fit['b'][-2*h:];amp=np.hypot(bh[2],bh[3]);ag=np.zeros(len(fit['b']));ag[-2*h+2:-2*h+4]=bh[2:4]/amp;ase=max(np.sqrt(max(0,ag@cov@ag)) for cov in fit['covs'].values())
 vectors=[];peaks=[];bounds=[]
 for centre in centres:
  grid=centre+np.linspace(-.12,.12,1201);hh=harmonics(grid,h);ii=int(np.argmax(hh@bh));vectors.append(hh[ii]);peaks.append(float(grid[ii]%1));bounds.append(ii in [0,1200])
 av,gg=ratio_grad(fit['b'],vectors[0]-vectors[1]);ase2=max(np.sqrt(max(0,gg@cov@gg)) for cov in fit['covs'].values())
 fit.update(cv=cv,N=N,H=H,ph=ph,scale=scale,amp=amp,dat=dat,row=row,centres=centres)
 rec=dict(radius=rad,h=h,contrast_ratio=value,se=float(se),second_harmonic_amplitude=float(amp),second_harmonic_snr=float(amp/ase),normalization=float(scale),blocks=fit['blocks'],adaptive=dict(value=av,se=float(ase2),peaks=peaks,boundary=any(bounds)))
 # A separate local polynomial check uses only the two peak windows.
 dx=np.column_stack([((ph-p+.5)%1)-.5 for p in centres]);pk=np.argmin(abs(dx),axis=1);xx=dx[np.arange(len(t)),pk];ok=abs(xx)<.10;u0=xx[ok]/.10;one=np.eye(2)[pk[ok]]
 LX=np.c_[one,one*u0[:,None],one*(u0*u0)[:,None]];ly=(y-N@fit['b'][:N.shape[1]])[ok];lf=wls(LX,ly,e[ok],t[ok],'tess',(.5,1,2));lc=np.r_[1,-1,np.zeros(4)];dd=contrast(lf,lc);rec['local']=dict(value=-dd['delta']/amp,se=dd['se']/amp+abs(dd['delta'])*ase/amp**2,n=int(ok.sum()))
 return fit,rec
def pixels(fit,oid,sec):
 dat=fit['dat'];X,w,t=fit['X'],fit['w'],fit['t'];fl=dat['flux'];Y=fl.reshape(len(t),-1)
 # Pixels with invalid archive padding are masked, not interpreted as flux.
 finite=np.all(np.isfinite(Y),axis=0);YY=np.where(np.isfinite(Y),Y,0);bet=np.linalg.lstsq(X*w[:,None],YY*w[:,None],rcond=1e-11)[0];res=YY-X@bet;bh=bet[-16:];amp=np.hypot(bh[2],bh[3]);amp[~finite]=np.nan
 cv=fit['cv'];cm=cv@bh;lin=(np.r_[np.zeros(X.shape[1]-16),cv]@fit['inv']@X.T)*w*w;ses=[]
 for days in [.5,1,2]:
  lab=np.floor((t-t.min())/days).astype(int);un=np.unique(lab);score=np.array([np.sum(lin[lab==k,None]*res[lab==k],axis=0) for k in un]);ses.append(np.sqrt(np.sum(score*score,axis=0)*len(un)/max(1,len(un)-1)*len(t)/max(1,len(t)-fit['rank'])))
 se=np.max(ses,axis=0);snr=np.divide(abs(cm),se,out=np.zeros_like(cm),where=se>0);snr[~finite]=np.nan;shape=fl.shape[1:]
 def where_max(v):
  yy,xx=np.unravel_index(np.nanargmax(v.reshape(shape)),shape);return [int(xx),int(yy)]
 axy=where_max(amp);sxy=where_max(snr);xy=dat['xy'];ac=np.r_[np.zeros(X.shape[1]-16),cv];apr=contrast(fit,ac)
 np.savez_compressed(ROOT/f'results/{oid}_s{sec}_pixels.npz',second_harmonic=amp.reshape(shape),contrast=cm.reshape(shape),contrast_snr=snr.reshape(shape),median=np.nanmedian(fl,axis=0),target_xy=xy)
 return dict(target_xy=xy,second_harmonic_max_xy=axy,second_harmonic_max_distance=float(np.linalg.norm(np.array(axy)-xy)),contrast_snr_max_xy=sxy,contrast_snr_max_distance=float(np.linalg.norm(np.array(sxy)-xy)),aperture_contrast_snr=abs(apr['z']))
def bootstrap_pair(fits0,seed,draws=300000):
 low,high=fits0;ns=[len(f['b']) for f in fits0];b=np.concatenate([f['b'] for f in fits0]);inv=block_diag(*[f['inv'] for f in fits0]);starts=np.r_[0,np.cumsum(ns)]
 def fun(bb):
  vals=[];gs=[]
  for k,f in enumerate(fits0):v,g=ratio_grad(bb[starts[k]:starts[k+1]],f['cv']);vals.append(v);gs.append(g)
  return vals[1]-vals[0],np.r_[-gs[0],gs[1]]
 obs,_=fun(b);b0=b.copy()
 for it in range(20):
  d,g=fun(b0)
  if abs(d)<1e-11:break
  b0-=inv@g*(d/(g@inv@g))
 null_d,g=fun(b0);assert abs(null_d)<1e-8
 scores_raw=[]
 for k,f in enumerate(fits0):
  X,w,iv=f['X'],f['w'],f['inv'];lev=np.sum((X@iv)*X,axis=1)*w*w;res=(f['y']-X@b0[starts[k]:starts[k+1]])/np.sqrt(np.maximum(.1,1-lev));lin=(g[starts[k]:starts[k+1]]@iv@X.T)*w*w;scores_raw.append(lin*res)
 rng=np.random.default_rng(seed);out={}
 for days in [2,4]:
  scores=[];counts=[]
  for f,vals in zip(fits0,scores_raw):
   lab=np.floor((f['t']-f['t'].min())/days).astype(int);un=np.unique(lab);scores.extend([sum(vals[lab==j]) for j in un]);counts.append(len(un))
  scores=np.array(scores);k=0
  for start in range(0,draws,5000):
   n=min(5000,draws-start);sgn=rng.choice([-1.,1.],size=(n,len(scores)));k+=int(np.sum(sgn@scores>=obs))
  out[str(days)]=dict(exceed=k,draws=draws,sector_clusters=counts,p=(k+1)/(draws+1),p95_upper=float(beta.ppf(.95,k+1,draws-k)) if k<draws else 1.)
 return dict(observed=float(obs),restricted_null_difference=float(null_d),blocks=out,p95_upper=max(v['p95_upper'] for v in out.values()))
def run(row,bootstrap=False):
 oid=row['oid'];centres=json.loads((ROOT/f'results/{oid}_ztf.json').read_text())['centre_reconstruction']['centres'];out=dict(oid=oid,sectors=[],comparisons=[]);mainfits=[]
 for sec in [row['sector_low'],row['sector_high']]:
  dat=load_tess(row,sec);rr={k:dat[k] for k in ['n','raw_valid_n','xy','cad','start_utc','end_utc']};rr.update(sector=sec,models={})
  for rad,h,label in [(1.5,8,'main'),(1.,8,'radius1'),(2.,8,'radius2'),(1.5,6,'order6'),(1.5,10,'order10')]:
   fit,rec=fit_tess(dat,row,centres,rad,h);rr['models'][label]=rec
   if label=='main':
    mainfits.append(fit);rr['pixel_check']=pixels(fit,oid,sec)
    pd.DataFrame(dict(hmjd_utc=fit['t'],phase=fit['ph'],corrected_flux=fit['y']-fit['N']@fit['b'][:fit['N'].shape[1]]+1,error=fit['e'],model=fit['H']@fit['b'][-16:]+1,residual=fit['res'])).to_csv(ROOT/f'results/{oid}_s{sec}_curve.csv',index=False)
    grid=np.arange(1000)/1000;pd.DataFrame(dict(phase=grid,model=hvector(grid,8,row,dat['cad'],np.mean(dat['t']))@fit['b'][-16:]+1)).to_csv(ROOT/f'results/{oid}_s{sec}_model.csv',index=False)
  out['sectors'].append(rr)
 for label in out['sectors'][0]['models']:
  a,b=[s['models'][label] for s in out['sectors']];dd=b['contrast_ratio']-a['contrast_ratio'];se=np.hypot(a['se'],b['se']);z=dd/se;df=min(a['blocks']['2'],b['blocks']['2'])-1
  out['comparisons'].append(dict(model=label,delta=float(dd),se=float(se),z=float(z),student_df=df,student_p=float(student_t.sf(z,df)),adaptive_delta=b['adaptive']['value']-a['adaptive']['value'],adaptive_boundary=a['adaptive']['boundary'] or b['adaptive']['boundary'],local_delta=b['local']['value']-a['local']['value']))
 if bootstrap:out['bootstrap']=bootstrap_pair(mainfits,oid%100000000+202610312)
 save_json(ROOT/f'results/{oid}_tess.json',out);print(oid,'TESS',[(v['model'],round(v['z'],3)) for v in out['comparisons']],'p95',out.get('bootstrap',{}).get('p95_upper'),flush=True)
 return out
if __name__=='__main__':
 for row in ROWS:
  if '--oid' in sys.argv and row['oid']!=int(sys.argv[sys.argv.index('--oid')+1]):continue
  try:run(row,'--bootstrap' in sys.argv)
  except Exception as e:
   import traceback;print(row['oid'],type(e).__name__,str(e),flush=True);traceback.print_exc()
