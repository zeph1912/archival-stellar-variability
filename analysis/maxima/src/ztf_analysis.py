"""IRSA quality-filtered maxima changes and night/week-cluster inference."""
from common import *
import sys
def load_irsa(oid,strict=True):
 d=pd.read_csv(ROOT/f'raw/ztf/{oid}_irsa.csv');d['t']=d.hjd-2400000.5
 ok=(d.catflags==0)&np.isfinite(d.t)&np.isfinite(d.mag)&(d.magerr>0)&(d.magerr<.15)
 if strict:ok&=(d.chi<3)&(abs(d.sharp)<.3)&(d.magzprms<.04)&(d.airmass<2)&(d.mag<d.limitmag-.5)
 return d[ok].sort_values('t').reset_index(drop=True)
def fit_frame(d,row,h=8,flex=4,nuisance=True,min_year=30):
 d=d.copy();d['year']=year(d.t);counts=d.groupby('year').size();years=sorted(counts[counts>=min_year].index.tolist());d=d[d.year.isin(years)].reset_index(drop=True)
 t,y,e=d.t.values,d.mag.values,d.magerr.values;lab=np.array([years.index(j) for j in d.year]);ph=phase(t,row)
 B=basis(ph,lab,len(years),h,flex);cols=[]
 if nuisance:
  for j in range(len(years)):
   m=lab==j;z=(t-np.mean(t[m]))/365.25;cols.extend([z*m,z*z*m])
  for col in ['clrcoeff','airmass','sharp','chi','magzprms']:
   if col in d:
    a=d[col].values;sd=np.std(a)
    if np.isfinite(sd) and sd>1e-10:cols.append((a-np.mean(a))/sd)
 X=np.column_stack([B]+cols);fit=wls(X,y,e,t);fit.update(d=d,lab=lab,years=years,phase=ph,nbase=B.shape[1],h=h,flex=flex)
 return fit
def phase_vector(fit,ph,j):
 v=basis(np.atleast_1d(ph),np.full(len(np.atleast_1d(ph)),j),len(fit['years']),fit['h'],fit['flex'])
 return np.pad(v,((0,0),(0,fit['X'].shape[1]-v.shape[1])))
def annual_vectors(fit,centres):
 out=[]
 for j in range(len(fit['years'])):
  a=phase_vector(fit,centres[0]+np.linspace(-.025,.025,41),j).mean(axis=0)
  b=phase_vector(fit,centres[1]+np.linspace(-.025,.025,41),j).mean(axis=0);out.append(a-b)
 return np.array(out)
def reconstruct_centres(row):
 j=json.loads((ROOT/f'raw/ztf/{row["oid"]}_snad.json').read_text());d=pd.DataFrame(j[str(row['r_id'])]['lc']);d['t']=d.mjd
 d=d[np.isfinite(d.mag)&np.isfinite(d.t)&(d.magerr>0)&(d.magerr<.15)].copy();d['year']=year(d.t)
 counts=d.groupby('year').size();years=sorted(counts[counts>=50].index.tolist());d=d[d.year.isin(years)];lab=np.array([years.index(y) for y in d.year]);ph=phase(d.t.values,row)
 X=np.column_stack([np.eye(len(years))[lab],harmonics(ph,8)]);fit=wls(X,d.mag.values,d.magerr.values,d.t.values)
 grid=np.arange(5000)/5000;curve=harmonics(grid,8)@fit['b'][-16:];eclipse=grid[np.argmax(curve)];off=(grid-eclipse)%1
 centres=[]
 for lo,hi in [(.1,.4),(.6,.9)]:
  ids=np.where((off>=lo)&(off<=hi))[0];centres.append(float(grid[ids[np.argmin(curve[ids])]]))
 return dict(centres=centres,primary_eclipse=float(eclipse),n=len(d),method='Recomputed from main-stream SNAD DR24 r light curve; global order-8 Fourier model with year offsets, 5000-phase grid. Original exact centres were lost.')
def adaptive(fit,row,centres):
 js=[fit['years'].index(row[k]) for k in ['year_low','year_high']];coefs=[];peaks=[];bounds=[]
 for j in js:
  vecs=[];pp=[]
  for centre in centres:
   grid=centre+np.linspace(-.12,.12,1201);V=phase_vector(fit,grid,j);vals=V@fit['b'];ii=int(np.argmin(vals));vecs.append(V[ii]);pp.append(float(grid[ii]%1));bounds.append(ii in [0,1200])
  coefs.append(vecs[0]-vecs[1]);peaks.append(pp)
 result=contrast(fit,coefs[1]-coefs[0]);result.update(peaks=peaks,boundary=any(bounds));return result
def local(d,row,centres,width=.1):
 t=d.t.values;yr=year(t);ph=phase(t,row);dx=np.column_stack([((ph-p+.5)%1)-.5 for p in centres]);peak=np.argmin(abs(dx),axis=1);dist=dx[np.arange(len(t)),peak]
 ok=(abs(dist)<width)&np.isin(yr,[row['year_low'],row['year_high']]);t=t[ok];yr=yr[ok];peak=peak[ok];dist=dist[ok];dd=d[ok];cell=(yr==row['year_high']).astype(int)*2+peak
 counts=np.bincount(cell,minlength=4)
 if min(counts)<6:return dict(valid=False,counts=counts.tolist())
 one=np.eye(4)[cell];u=dist/width;tm=np.array([np.mean(t[yr==y]) for y in yr]);z=(t-tm)/365.25
 X=np.column_stack([one,one*u[:,None],u*u*(peak==0),u*u*(peak==1),z*(yr==row['year_low']),z*(yr==row['year_high'])]);fit=wls(X,dd.mag.values,dd.magerr.values,t)
 c=np.r_[-1,1,1,-1,np.zeros(X.shape[1]-4)];res=contrast(fit,c);res.update(valid=True,counts=counts.tolist());return res
def run(row,boot=False):
 oid=row['oid'];cr=reconstruct_centres(row);centres=cr['centres'];out=dict(oid=oid,centre_reconstruction=cr,bands={})
 for band in ['g','r']:
  bid=row[f'{band}_id'];p=ROOT/f'raw/ztf/{bid}_irsa.csv'
  if not p.exists() and band=='r' and row['r_alt_id']:bid=row['r_alt_id']
  d=load_irsa(bid);record=dict(stream_id=bid,n_strict=len(d),models={})
  for label,h,flex,nu in [('main',8,4,True),('order6',6,3,True),('order10',10,5,True),('fully_flexible',8,8,True),('no_nuisance',8,4,False)]:
   fit=fit_frame(d,row,h,flex,nu);C=annual_vectors(fit,centres);jl,jh=[fit['years'].index(row[k]) for k in ['year_low','year_high']];c=C[jh]-C[jl];rs=contrast(fit,c)
   rs.update(years=fit['years'],annual_delta=C@fit['b'],annual_se=[max(np.sqrt(np.maximum(0,np.diag(C@v@C.T)))) for v in []])
   rs['annual_se']=np.max([np.sqrt(np.maximum(0,np.diag(C@v@C.T))) for v in fit['covs'].values()],axis=0)
   if label in ['main','order6']:rs['adaptive']=adaptive(fit,row,centres)
   record['models'][label]=rs
   if label=='main':
    d2=fit['d'].copy();d2['phase']=fit['phase'];d2['model']=fit['X']@fit['b'];d2['residual']=fit['res'];d2.to_csv(ROOT/f'results/{oid}_{band}_quality.csv',index=False)
    grid=np.arange(1000)/1000
    pd.DataFrame({'phase':grid,**{str(y):phase_vector(fit,grid,i)@fit['b'] for i,y in enumerate(fit['years'])}}).to_csv(ROOT/f'results/{oid}_{band}_phase_model.csv',index=False)
    if band=='g' and boot:record['bootstrap']=restricted_bootstrap(fit,c,oid%100000000+20261031)
  record['local']={str(w):local(d,row,centres,w) for w in [.08,.1,.12]};out['bands'][band]=record
 out['difference_from_recorded_g_delta']=(out['bands']['g']['models']['main']['delta']-row['previous_g_delta']) if row.get('previous_g_delta') is not None else None
 save_json(ROOT/f'results/{oid}_ztf.json',out)
 print(oid,'centres',centres,'g/r',[(b,out['bands'][b]['models']['main']['delta'],out['bands'][b]['models']['main']['z']) for b in ['g','r']],'old_diff',out['difference_from_recorded_g_delta'],flush=True)
 return out
if __name__=='__main__':
 for row in ROWS:
  if '--oid' in sys.argv and row['oid']!=int(sys.argv[sys.argv.index('--oid')+1]):continue
  try:run(row,'--bootstrap' in sys.argv)
  except Exception as e:print(row['oid'],type(e).__name__,str(e),flush=True)
