"""Draw the secondary-period figure and export its plotted measurements and curves."""
from pathlib import Path
import json,numpy as np,pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from analysis import ROOT,OLD,OUT,TARGETS,T0,wave,years,ls,clean,arrays
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.labelsize':9,'axes.titlesize':9,'xtick.labelsize':8,'ytick.labelsize':8,'pdf.fonttype':42})
FD=ROOT/'output/figure_data';FD.mkdir(parents=True,exist_ok=True)
FIG=ROOT/'output/figures';FIG.mkdir(parents=True,exist_ok=True)

def binned(ax,ph,y,e,color,bins=20):
 edges=np.linspace(0,1,bins+1)
 for lo,hi in zip(edges[:-1],edges[1:]):
  m=(ph>=lo)&(ph<hi)
  if m.sum()<2:continue
  w=1/e[m]**2;mean=np.average(y[m],weights=w);se=np.sqrt(np.average((y[m]-mean)**2,weights=w)/m.sum())
  ax.errorbar((lo+hi)/2,mean,se,fmt='o',ms=3,color=color,capsize=1,lw=.8,zorder=5)

def main():
 fig,axs=plt.subplots(2,3,figsize=(7.25,4.7));fig.subplots_adjust(left=.085,right=.97,bottom=.11,top=.91,wspace=.37,hspace=.65)
 dense=np.linspace(0,1,501)
 for i,spec in enumerate(TARGETS):
  oid=spec['oid'];f1,f2=spec['f1'],spec['f2'];raw=pd.read_csv(OLD/f'{oid}/ztf_cone.csv')
  for j,(band,key,col) in enumerate([('r','oid','#a63c32'),('g','gid','#247963')]):
   ax=axs[i,j];d=clean(raw[raw.oid==spec[key]]);t,y,e=arrays(d);N=np.column_stack([years(t),wave(t,f1,2)]);X=np.column_stack([N,wave(t,f2)]);_,b,_=ls(X,y,e);iso=y-N@b[:-2];ph=((t-T0)*f2)%1;model=np.sin(2*np.pi*dense)*b[-2]+np.cos(2*np.pi*dense)*b[-1]
   ax.scatter(ph,iso,s=3,alpha=.22,color=col,rasterized=True);binned(ax,ph,iso,np.hypot(e,.015),col);ax.plot(dense,model,color='black',lw=1.1);ax.set_title(f'({chr(97+i*3+j)}) ZTF {band}  |  N = {len(t)}',loc='left');ax.set_ylabel('Residual magnitude');ax.invert_yaxis();pd.DataFrame({'hmjd':t,'mag':y,'magerr':e,'phase':ph,'primary_and_mean':N@b[:-2],'secondary_isolated_mag':iso,'secondary_model_mag':X[:,-2:]@b[-2:]}).to_csv(FD/f'{oid}_ztf_{band}.csv',index=False);pd.DataFrame({'phase':dense,'model_mag':model}).to_csv(FD/f'{oid}_ztf_{band}_curve.csv',index=False)
  ax=axs[i,2]
  if i==0:
   d=pd.read_csv(OUT/f'{oid}_ps1_fit.csv');ph=d.secondary_phase.to_numpy();iso=d.secondary_isolated.to_numpy();err=d.magerr.to_numpy();cols=['#2a7f62','#b34c41','#8b5598','#b38420','#426da1']
   for k,c in zip(range(1,6),cols):
    m=d.filter_id==k;ax.errorbar(ph[m],iso[m],err[m],fmt='o',ms=3,color=c,alpha=.85,lw=.6,label='grizy'[k-1])
   b=np.linalg.lstsq(np.column_stack([np.sin(2*np.pi*ph),np.cos(2*np.pi*ph)]),d.secondary_model.to_numpy(),rcond=None)[0];model=np.sin(2*np.pi*dense)*b[0]+np.cos(2*np.pi*dense)*b[1];ax.plot(dense,model,color='black',lw=1.1);ax.invert_yaxis();ax.set_title('(c) PS1  |  N = 56',loc='left');ax.set_ylabel('Residual magnitude');ax.legend(ncol=5,fontsize=6,loc='upper center',bbox_to_anchor=(.5,1.02),frameon=False,columnspacing=.5,handletextpad=.1);d.to_csv(FD/f'{oid}_ps1.csv',index=False);pd.DataFrame({'phase':dense,'model_mag':model}).to_csv(FD/f'{oid}_ps1_curve.csv',index=False)
  else:
   for sector,col in [(19,'#286a99'),(43,'#c06b26')]:
    d=pd.read_csv(OUT/f'{oid}_tess_s{sector}_fit.csv');ph=d.secondary_phase.to_numpy();S=np.column_stack([np.sin(2*np.pi*ph),np.cos(2*np.pi*ph)]);b=np.linalg.lstsq(S,d.secondary_model.to_numpy(),rcond=None)[0];delta=np.arctan2(b[1],b[0])/(2*np.pi)-.25;phase=(ph+delta)%1;iso=d.secondary_isolated.to_numpy();binned(ax,phase,iso,np.maximum(d.relative_error.to_numpy(),1e-6),col);amp=np.hypot(*b);ax.plot(dense,amp*np.cos(2*np.pi*dense),color=col,lw=1.1,label=f'Sector {sector}');d['aligned_phase']=phase;d.to_csv(FD/f'{oid}_tess_s{sector}.csv',index=False);pd.DataFrame({'phase':dense,'model_relative_flux':amp*np.cos(2*np.pi*dense)}).to_csv(FD/f'{oid}_tess_s{sector}_curve.csv',index=False)
   ax.set_title('(f) TESS',loc='left');ax.set_ylabel('Residual relative flux');ax.legend(fontsize=7,loc='upper right',frameon=False);ax.set_ylim(-.025,.025)
  for ax in axs[i]:ax.set_xlim(0,1);ax.set_xlabel('Secondary phase');ax.axhline(0,color='.75',lw=.5,zorder=0);ax.tick_params(direction='in');ax.spines[['top','right']].set_visible(False)
  fig.text(.085,.965-i*.49,f'ZTF {oid}   |   '+('1.395129 h' if i==0 else '13.01544 h'),fontweight='bold',fontsize=10)
 fig.savefig(FIG/'fig1.pdf');fig.savefig(FIG/'fig1.png',dpi=200);plt.close(fig)
 (FD/'README.txt').write_text('Data behind Figure 1: Two-frequency Variability in ZTF 766204400015360 and ZTF 658204100013603\n\nThe observational CSVs correspond to the labeled panels: ZTF r, ZTF g and PS1 for 766204400015360; ZTF r, ZTF g and TESS sectors 19 and 43 for 658204100013603. Each companion *_curve.csv gives the plotted fitted line.\n\nZTF: hmjd is HJD(UTC)-2400000.5; mag and magerr are archive PSF magnitudes and errors. primary_and_mean is the fitted dominant variation plus annual offset. secondary_isolated_mag is mag minus that fit. phase uses HMJD 59580 and the r-band secondary frequency.\nPS1: hmjd is the heliocentric UTC time converted from MJD(TAI); mag_ab and magerr are AB magnitudes and propagated errors. filter_id 1-5 denotes g,r,i,z,y. primary_and_mean includes separate filter means and dominant waveforms. secondary_phase uses HMJD 59580. secondary_isolated is mag_ab minus primary_and_mean.\nTESS: btjd is BJD(TDB)-2457000. relative_flux is background-subtracted aperture flux divided by its median; relative_error is the propagated aperture error; background is the outer-pixel median in electrons/s/pixel. primary_and_trend is the dominant variation plus spline and background terms. secondary_isolated is relative_flux minus primary_and_trend. secondary_phase uses the r frequency and numerical reference 59580 in BTJD coordinates; aligned_phase shifts each sector so fitted maximum flux is phase zero. This shift is only for display. residual is the observation minus the complete fit.\n\nMagnitudes and residual magnitudes are in mag; times are in days; all phases are dimensionless. Curve columns give phase and model magnitude or relative flux. The analysis applies no flux or magnitude clipping. Larger symbols are bin averages; TESS is displayed as bin averages only. All observations used to construct the bins are supplied.\n')
if __name__=='__main__':main()
