"""Actual-sampling null and signed-injection checks for the new estimator.

The signal is the sector-19 TESS-only harmonic profile, sampled on each actual
sector grid. Tests are noiseless algorithm checks, not false-alarm simulations.
They expose bias from sampling, exposure integration, and local shape mismatch.
"""
import tess_local_eclipses as L
from tess_local_eclipses import *

def main():
 L.MATCH_CADENCE=True
 rows=json.loads((ROOT/'results/timing_followup_frozen.json').read_text());final={r['objectid']:r for r in json.loads((ROOT/'results/final_timing_fits.json').read_text())};out=[]
 for row in rows:
  oid=row['objectid'];f=final[oid]['models']['h8_flex2']['quadratic']['f'];row['fref']=f
  coef=prepare(ROOT/f'raw/tess/{oid}_s19.fits',row,1.5)[4];centres=reference_centres(coef);width=.18 if oid==610215300000743 else .12
  data=[]
  for path in sorted((ROOT/'raw/tess').glob(f'{oid}_s*.fits')):
   t,y,e,cad,_,xy=prepare(path,row,1.5);data.append((int(path.stem.split('_s')[1]),t,e,cad))
  tests=[]
  for q in [0.,-.006 if oid==610215300000743 else -.018,.006 if oid==610215300000743 else .018]:
   points=[[],[]]
   for sec,t,e,cad in data:
    # Harmonic profile integrated using Gauss-Legendre quadrature. The
    # instantaneous quadratic phase, not a mean sector phase, is injected.
    nodes,weights=np.polynomial.legendre.leggauss(16);syn=np.zeros(len(t))
    for u,w in zip(nodes,weights):
     tt=t+u*cad/2;ph=f*(tt-T0)+q*((tt-T0)/1000)**2
     X=np.column_stack([v for k in range(1,13) for v in (np.sin(2*np.pi*k*ph),np.cos(2*np.pi*k*ph))]);syn+=w/2*(1+X@coef)
    for k,c in enumerate(centres):points[k].append(local(t,syn,e,f,cad,c,width,6,True))
   fits=[timing_fit(p,f) for p in points];expected=-2*q/f**2/1e6*365.25*86400
   r={'q_injected':q,'pdot_equivalent_injected':expected,'primary':fits[0],'secondary':fits[1],'points':points};tests.append(r)
   print(oid,q,expected,[(v['pdot_s_year'],v['q_phase']) for v in fits],flush=True)
  out.append({'oid':oid,'tests':tests,'scope':'Noiseless algorithm checks; these do not calibrate astrophysical, instrumental or correlated-noise false positives.'});(ROOT/'results/local_estimator_checks.json').write_text(json.dumps(out,indent=2))

if __name__=='__main__':main()
