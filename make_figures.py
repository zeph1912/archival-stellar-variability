"""Regenerate the report's scientific figures from the released measurements."""
from pathlib import Path
import json,numpy as np,pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
R=Path(__file__).resolve().parent;D=R/'data';F=R/'figures';F.mkdir(exist_ok=True)
plt.rcParams.update({'font.family':'DejaVu Serif','font.size':10,'axes.titlesize':10,'axes.labelsize':10,'xtick.labelsize':8,'ytick.labelsize':8,'axes.spines.top':False,'axes.spines.right':False,'axes.linewidth':.7,'lines.linewidth':1.2,'pdf.fonttype':42,'savefig.bbox':'tight'})
BLUE='#0072B2';ORANGE='#D55E00';GREEN='#009E73';PURPLE='#7b4a9e'
def save(fig,name):
 fig.savefig(F/(name+'.pdf'));fig.savefig(F/(name+'.png'),dpi=180);plt.close(fig)
def bins(ax,ph,y,e,color,n=24):
 for lo in np.linspace(0,1,n,endpoint=False):
  m=(ph>=lo)&(ph<lo+1/n)&np.isfinite(y)&np.isfinite(e)
  if m.sum()<3:continue
  w=1/np.maximum(e[m],1e-8)**2;mu=np.average(y[m],weights=w);se=np.sqrt(np.average((y[m]-mu)**2,weights=w)/m.sum())
  ax.errorbar(lo+.5/n,mu,yerr=se,fmt='o',color=color,ms=3.3,lw=.8,capsize=1.3,zorder=5)
from make_variability_overview import main as make_overview
with plt.rc_context():
 make_overview(D,F)
# Secondary periods, two smooth-waveform sources.
fig,axs=plt.subplots(2,3,figsize=(9.2,5.6),layout='constrained');d=D/'secondary_periods'
for row,oid in enumerate([766204400015360,658204100013603]):
 for col,band in enumerate(['r','g']):
  ax=axs[row,col];x=pd.read_csv(d/f'{oid}_ztf_{band}.csv');c=pd.read_csv(d/f'{oid}_ztf_{band}_curve.csv');color=ORANGE if band=='r' else BLUE
  ax.scatter(x.phase,x.secondary_isolated_mag,s=5,c=color,alpha=.16,rasterized=True);bins(ax,x.phase.to_numpy(),x.secondary_isolated_mag.to_numpy(),np.hypot(x.magerr.to_numpy(),.015),color)
  ax.plot(c.phase,c.model_mag,c='black',lw=1.2);ax.invert_yaxis();ax.set_ylabel('Residual magnitude (mag)');ax.set_title(f'{oid}\nZTF {band}, N={len(x)}',fontsize=9)
 ax=axs[row,2]
 if row==0:
  x=pd.read_csv(d/f'{oid}_ps1.csv');c=pd.read_csv(d/f'{oid}_ps1_curve.csv')
  for k,color in enumerate([BLUE,ORANGE,GREEN,PURPLE,'#b88b27'],1):
   s=x[x.filter_id==k];ax.errorbar(s.secondary_phase,s.secondary_isolated,yerr=s.magerr,fmt='o',color=color,ms=3,lw=.6,label='grizy'[k-1])
  ax.plot(c.phase,c.model_mag,c='black');ax.invert_yaxis();ax.set_ylabel('Residual magnitude (mag)');ax.set_title('Pan-STARRS1, N=56');ax.legend(ncol=5,frameon=False,fontsize=7,handletextpad=.1,columnspacing=.4)
 else:
  for sec,color in [(19,BLUE),(43,ORANGE)]:
   x=pd.read_csv(d/f'{oid}_tess_s{sec}.csv');c=pd.read_csv(d/f'{oid}_tess_s{sec}_curve.csv');bins(ax,x.aligned_phase.to_numpy(),1000*x.secondary_isolated.to_numpy(),1000*x.relative_error.to_numpy(),color)
   ax.plot(c.phase,1000*c.model_relative_flux,c=color,label=f'Sector {sec}')
  ax.set_ylabel('Residual relative flux (ppt)');ax.set_title('TESS');ax.legend(fontsize=8,frameon=False)
for ax in axs.flat:ax.set_xlim(0,1);ax.set_xlabel('Secondary phase');ax.axhline(0,c='.8',lw=.5,zorder=0)
save(fig,'secondary_periods')
# Longer eclipse-like waveform and prediction in three TESS sectors.
d=D/'eclipse_signal';models=json.loads((d/'models.json').read_text());fig,axs=plt.subplots(2,3,figsize=(9.2,5.5),layout='constrained')
for col,band in enumerate(['r','g','i']):
 ax=axs[0,col];x=pd.read_csv(d/f'ztf_{band}.csv');color=[ORANGE,BLUE,PURPLE][col];ax.scatter(x.secondary_phase,x.secondary_isolated,s=4,c='.5',alpha=.2,rasterized=True);bins(ax,x.secondary_phase.to_numpy(),x.secondary_isolated.to_numpy(),x.error.to_numpy(),color,30);v=models['ztf_'+band];ax.plot(v['phase'],v['model'],color='black');ax.invert_yaxis();ax.set_title(f'ZTF {band}, N={len(x)}');ax.set_ylabel('Residual magnitude (mag)')
for col,sec in enumerate([14,40,74]):
 ax=axs[1,col];x=pd.read_csv(d/f'tess_s{sec}.csv');bins(ax,x.phase.to_numpy(),1000*x.secondary_isolated.to_numpy(),1000*x.relative_error.to_numpy(),BLUE,30);v=models[f'tess_s{sec}'];ax.plot(v['phase'],1000*np.array(v['model']),color='black');ax.set_title(f'TESS sector {sec}, N={len(x)}');ax.set_ylabel('Residual relative flux (ppt)')
for ax in axs.flat:ax.set_xlim(0,1);ax.set_xlabel('Longer-signal phase');ax.axhline(0,c='.8',lw=.5,zorder=0)
save(fig,'eclipse_signal')
# Eclipse timing: data retain primary/secondary differences.
d=D/'eclipse_timing';x=pd.read_csv(d/'tess_eclipse_centres.csv');fits=json.loads((d/'independent_timing_fits.json').read_text());fig,axs=plt.subplots(3,1,figsize=(7.2,7.5),layout='constrained');l=pd.read_csv(d/'linear_seasonal_timing.csv');ax=axs.flat[0]
for band,color,mark in [('g',BLUE,'o'),('r',ORANGE,'s')]:
 v=l[(l.band==band)&(l.kind=='all')];xx=v.bmjd_tdb.to_numpy();yy=v.oc_min.to_numpy();ee=v.oc_error_min.to_numpy();ax.errorbar(xx,yy,yerr=ee,fmt=mark,color=color,ms=3,label='ZTF '+band,lw=.8);u=(xx-59580)/1000;X=np.column_stack([np.ones(len(u)),u,u*u]);b=np.linalg.lstsq(X/ee[:,None],yy/ee,rcond=None)[0];g=np.linspace(xx.min(),xx.max(),200);z=(g-59580)/1000;ax.plot(g,b[0]+b[1]*z+b[2]*z*z,color=color)
ax.set_title('LINEAR 2542844');ax.legend(fontsize=8,frameon=False)
order=[610215300000743,658204200002564];titles=['WISE J045717.8+285045','GSC 02388-00002']
for ax,oid,title in zip(list(axs.flat)[1:],order,titles):
 for kind,color,mark in [('primary',BLUE,'o'),('secondary',ORANGE,'s')]:
  v=x[(x.oid==oid)&(x.eclipse==kind)].sort_values('epoch_bmjd_tdb');ax.errorbar(v.epoch_bmjd_tdb,v.oc_minutes,yerr=v.error_minutes,fmt=mark,color=color,ms=4,label=kind,lw=.8);b=next(a['quadratic_oc'] for a in fits if a['oid']==oid and a['eclipse']==kind)
  if oid==658204200002564:ax.plot(v.epoch_bmjd_tdb,v.oc_minutes,color=color)
  else:
   g=np.linspace(v.epoch_bmjd_tdb.min(),v.epoch_bmjd_tdb.max(),200);z=(g-59580)/1000;ax.plot(g,b[0]+b[1]*z+b[2]*z*z,color=color)
 ax.set_title(title);ax.legend(fontsize=8,frameon=False,loc='best')
for ax in axs.flat:ax.set_xlabel(r'BJD$_{\rm TDB}$ $-$ 2400000.5');ax.set_ylabel('O−C (min)');ax.axhline(0,c='.75',lw=.5);ax.ticklabel_format(useOffset=False)
save(fig,'eclipse_timing')
# Annual shape evolution for all twelve retained sources.
d=D/'changing_maxima';s=pd.read_csv(d/'source_summary.csv').query("status=='preferred_observational_candidate'").sort_values('ra');a=pd.read_csv(d/'annual_maxima.csv');t=pd.read_csv(d/'tess_contrasts.csv');fig,axs=plt.subplots(4,3,figsize=(9.2,9),layout='constrained')
for ax,(_,r) in zip(axs.flat,s.iterrows()):
 for band,color,mark,offset in [('g',BLUE,'o',-.06),('r',ORANGE,'s',.06)]:
  v=a[(a.oid==r.oid)&(a.band==band)];ax.errorbar(v.year+offset,v.contrast_mag,yerr=v.error_mag,fmt=mark+'-',color=color,ms=3,lw=.8,label=band)
 ax.set_title(str(r.oid)+'\n'+str(r['name']).replace('ZTF',''),fontsize=8.5);ax.set_xticks([2018,2021,2024]);ax.axhline(0,c='.75',lw=.5)
for ax in axs[-1]:ax.set_xlabel('Year bin')
for ax in axs[:,0]:ax.set_ylabel('Maxima contrast (mag)')
axs[0,0].legend(ncol=2,fontsize=8,frameon=False);save(fig,'maxima_evolution')
fig,ax=plt.subplots(figsize=(9.2,6.8));labels=[]
for i,(_,r) in enumerate(s.iterrows()):
 v=t[t.oid==r.oid].sort_values('start_utc');xx=v.contrast_ratio.to_numpy();e=v.error_ratio.to_numpy();ax.plot(xx,[i,i],c='.7',lw=1)
 for k,(color,mark,lab) in enumerate([(BLUE,'o','Earlier TESS epoch'),(ORANGE,'s','Later TESS epoch')]):ax.errorbar(xx[k],i,xerr=e[k],fmt=mark,color=color,ms=5,label=lab if i==0 else None)
 vv=list(v.itertuples());labels.append(str(r.oid)+'  |  '+f'S{vv[0].sector} ({str(vv[0].start_utc)[:4]}) to S{vv[1].sector} ({str(vv[1].start_utc)[:4]})')
ax.set_yticks(range(len(labels)),labels,fontsize=8.5);ax.invert_yaxis();ax.axvline(0,c='.7',lw=.6);ax.set_xlabel('$(F_B-F_A)/H_2$ (positive when A is fainter)');ax.legend(loc='lower center',bbox_to_anchor=(.5,1.01),ncol=2,fontsize=9,frameon=False);fig.tight_layout();save(fig,'maxima_tess')
# Real TESS image, retained for the aperture interpretation.
from astropy.io import fits
from astropy.wcs import WCS
from matplotlib.colors import AsinhNorm
with fits.open(R/'analysis/eclipse/raw/tess_s74.fits') as h:
 im=np.nanmedian(h[1].data['FLUX'],axis=0);w=WCS(h[2].header);xp,yp=w.world_to_pixel_values(289.74395433969,44.51536706947)
fig,ax=plt.subplots(figsize=(5.2,4.6));v=ax.imshow(im,origin='lower',cmap='cividis',norm=AsinhNorm(linear_width=100));ax.plot(xp,yp,'+',color='white',ms=13,mew=1.6)
for rad,style in [(1,'-'),(1.5,'--'),(2,':')]:ax.add_patch(Circle((xp,yp),rad,fill=False,color='white',ls=style,lw=1,label=f'{rad:g}-pixel aperture'))
ax.set_xlabel('Cutout column (pixel)');ax.set_ylabel('Cutout row (pixel)');ax.set_title('TESS sector 74: ZTF 766204400044402');ax.legend(fontsize=8,facecolor='#f4f4f4',framealpha=.9,loc='upper right');fig.colorbar(v,ax=ax,label='Median calibrated flux (electrons s$^{-1}$ pixel$^{-1}$)');save(fig,'tess_field')
from make_gsc_field import main as make_field
with plt.rc_context():
 make_field(D/'eclipse_timing'/'v6_gsc_s59_pixels.npz',F)
print('Rendered eight figures from the released measurements.')
