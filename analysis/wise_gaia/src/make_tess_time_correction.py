"""Replace TESScut's CCD-centre correction with a target-direction correction.

TIME-TIMECORR is spacecraft TDB. The added geometric delay is computed from
Earth's barycentric vector and the target direction. It neglects the TESS-Earth
vector, bounded here by 1.5 light-seconds. This explicit bound is retained in
the report; these are approximate target BJD_TDB, not subsecond ephemerides.
The conservative bound exceeds the nominal ~59 Earth-radii TESS apogee delay.
"""
from pathlib import Path
import json
import numpy as np
from astropy.io import fits
from astropy.time import Time
from astropy.coordinates import SkyCoord,get_body_barycentric
from astropy.constants import c
import astropy.units as u
ROOT=Path(__file__).resolve().parents[1]
def main():
 out=[]
 for p in sorted((ROOT/'raw/tess').glob('*s*.fits')):
  if int(p.stem.split('_')[0]) not in [610215300000743, 657201400029712]:continue
  with fits.open(p) as h:
   t=h[1].data['TIME'].astype(float)+h[1].header['BJDREFI']+h[1].header.get('BJDREFF',0.)
   tc=h[1].data['TIMECORR'].astype(float);ok=np.isfinite(t)&np.isfinite(tc)
   tt=Time(t[ok]-tc[ok],format='jd',scale='tdb');pos=SkyCoord(h[0].header['RA_OBJ']*u.deg,h[0].header['DEC_OBJ']*u.deg)
   earth=get_body_barycentric('earth',tt);delay=(earth.xyz.T@pos.cartesian.xyz/c).to_value(u.day)
   corrected=np.full(len(t),np.nan);corrected[ok]=t[ok]-tc[ok]+delay-2400000.5;diff=(delay-tc[ok])*86400
   path=ROOT/f'results/{p.stem}_target_times.npz';np.savez_compressed(path,bmjd_tdb_approx=corrected,delta_seconds=diff)
   row={'file':p.name,'time_cache':str(path.relative_to(ROOT)),'delta_seconds_min_median_max':np.quantile(diff,[0,.5,1]).tolist(),'remaining_spacecraft_position_bound_seconds':1.5,'time_convention':'approximate target BJD_TDB minus 2400000.5; geocentric geometric delay substituted for CCD-centre spacecraft delay'};out.append(row);print(row,flush=True)
 (ROOT/'results/tess_time_correction.json').write_text(json.dumps(out,indent=2))
if __name__=='__main__':main()
