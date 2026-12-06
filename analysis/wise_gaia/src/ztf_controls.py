"""Neighbour attribution, independent field, and conditional g-band scores."""
from final_timing import *
from score_validation import test
from scipy.optimize import minimize_scalar

def bracketed_null(d,f0,flex=2):
 t,y,e=arr(d);span=1.5/np.ptp(t);grid=np.linspace(f0-span,f0+span,121)
 def fun(f):return regression(matrix(t,f,0,8,flex),y,e)[0]
 vals=np.array([fun(f) for f in grid]);j=vals.argmin();a,b=grid[max(0,j-1)],grid[min(120,j+1)]
 z=minimize_scalar(fun,bounds=(a,b),method='bounded',options={'xatol':1e-13});c,coef=regression(matrix(t,z.x,0,8,flex),y,e)
 return {'f':float(z.x),'q':0.,'chi':c,'beta':coef.tolist(),'n':len(t),'grid_min_index':int(j)}

def main():
 rows=json.loads((ROOT/'results/final_timing_fits.json').read_text());out=[]
 for row in rows:
  oid=row['objectid'];best=row['models']['h8_flex2']['quadratic'];raw=pd.read_csv(ROOT/f'raw/ztf/{oid}_cone.csv');f,q=best['f'],best['q'];controls=[]
  for sid,dd in raw.groupby('oid'):
   d=clean(dd)
   if len(d)<50:continue
   d=convert(d,row['ra'],row['dec']);t,y,e=arr(d);X=design(t,f,q,8);c,b=regression(X,y,e);base=X[:,:-16];c0,_=regression(base,y,e)
   p=np.linspace(0,1,2001);W=np.column_stack([v for k in range(1,9) for v in [np.sin(2*np.pi*k*p),np.cos(2*np.pi*k*p)]]);wave=W@b[-16:]
   md=float(np.median(y));flux=3631e6*10**(-.4*(md+wave));ra=float(dd.ra.median());dec=float(dd.dec.median());sep=float(np.hypot((ra-row['ra'])*np.cos(np.deg2rad(row['dec'])),dec-row['dec'])*3600)
   r={'oid':int(sid),'n':len(d),'band':d.filtercode.iloc[0],'ra':ra,'dec':dec,'separation_arcsec':sep,'median_mag':md,'periodic_gain':1-c/c0,'peak_to_peak_mag':float(np.ptp(wave)),'periodic_peak_to_peak_flux_microjy':float(np.ptp(flux))}
   controls.append(r)
   if sid in [1655208100016609,1655108100010257]:
    # Timing laws frozen by the original field; independently refit only shape
    # and annual offsets to this additional detector/field's measurements.
    aa=row['models']['h8_flex2']['linear'];ca,_=regression(matrix(t,aa['f'],0,8,0),y,e);cb,_=regression(matrix(t,f,q,8,0),y,e)
    r['frozen_main_field_test']={'linear_chi':ca,'quadratic_chi':cb,'gain':1-cb/ca,'scope':'conditional timing comparison, independent 8-harmonic shape and annual offsets; no free timing parameters'}
    d.to_csv(ROOT/f'results/{oid}_extra_{sid}_barycentric.csv',index=False)
  # Check a wide, explicitly scanned constant-frequency null before score test.
  scores=[]
  for quality in ['default','strict']:
   d=pd.read_csv(ROOT/f'results/{oid}_g_barycentric.csv');d=clean(d,quality=='strict');null=bracketed_null(d,f)
   for days in [1,30,90]:
    z=test(d,null['f'],days,seed=20261030+days+oid%10000+(1000 if quality=='strict' else 0));z.update(quality=quality,bracketed_null_f=null['f'],bracketed_null_chi=null['chi']);scores.append(z);print('SCORE',oid,z,flush=True)
  rr={'oid':oid,'neighbour_controls':controls,'g_score_tests':scores};out.append(rr);(ROOT/'results/ztf_controls.json').write_text(json.dumps(out,indent=2))
  print('NEIGHBOURS',oid,json.dumps(controls),flush=True)

if __name__=='__main__':main()
