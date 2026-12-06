"""Check the released numerical measurements and their scientific relationships."""
from pathlib import Path
import json,subprocess,sys
import numpy as np,pandas as pd
R=Path(__file__).resolve().parent
f=pd.read_csv(R/'findings.csv',dtype={'oid':str,'tic':str}).fillna('')
assert len(f)==f.oid.nunique()==18
assert f.kind.value_counts().to_dict()=={'changing_maxima':12,'eclipse_timing':3,'secondary_period':2,'eclipse_signal':1}
# The maxima changes are computed at fixed years in both independent filters.
d=R/'data/changing_maxima';s=pd.read_csv(d/'source_summary.csv',dtype={'oid':str});a=pd.read_csv(d/'annual_maxima.csv',dtype={'oid':str});t=pd.read_csv(d/'tess_contrasts.csv',dtype={'oid':str})
assert set(s.oid)==set(f[f.kind=='changing_maxima'].oid)
assert len(t)==24 and t.groupby('oid').size().eq(2).all()
for r in s.itertuples():
 for band in ['g','r']:
  z=a[(a.oid==r.oid)&(a.band==band)].set_index('year')
  change=float(z.loc[r.year_later,'contrast_mag']-z.loc[r.year_earlier,'contrast_mag'])
  ref=r.g_delta_chronological_mag if band=='g' else r.r_delta_mag*np.sign(r.g_delta_chronological_mag)
  assert np.isclose(change,ref,rtol=0,atol=1e-9),(r.oid,band,change,ref)
 v=t[t.oid==r.oid].sort_values('start_utc')
 assert np.all(v.second_harmonic_snr>=10)
 assert abs(np.diff(v.contrast_ratio)[0])/np.hypot(*v.error_ratio)>3
assert np.isclose(abs(s.g_delta_chronological_mag).min(),.024644862119520692)
assert np.isclose(abs(s.g_delta_chronological_mag).max(),.14565878217404055)
# Recompute the timing fit independently from the released eclipse centres.
d=R/'data/eclipse_timing';z=pd.read_csv(d/'tess_eclipse_centres.csv');ref=json.loads((d/'independent_timing_fits.json').read_text())
assert len(z)==46
for r in ref:
 v=z[(z.oid==r['oid'])&(z.eclipse==r['eclipse'])];u=(v.epoch_bmjd_tdb.to_numpy()-59580)/1000
 X=np.column_stack([np.ones(len(u)),u,u*u]);e=v.error_minutes.to_numpy();y=v.oc_minutes.to_numpy()
 b=np.linalg.lstsq(X/e[:,None],y/e,rcond=None)[0]
 assert np.allclose(b,r['quadratic_oc'],rtol=1e-6,atol=1e-7)
 chi=float(np.sum(((y-X@b)/e)**2));assert np.isclose(chi,r['chi_quadratic'],atol=1e-7)
 rate=2*b[2]/1440/1e6/v.fref.iloc[0]*365.25*86400
 assert np.isclose(rate,r['pdot_s_year'],atol=1e-7)
# The plotted GSC field is a released data product, not a new detection.
field=R/'data/eclipse_timing/v6_gsc_s59_pixels.npz'
generated=R/'analysis/gsc/results/v6_gsc_s59_pixels.npz'
with np.load(field,allow_pickle=False) as img:
 assert img['median'].shape==img['difference'].shape==(11,11)
 if generated.exists():
  with np.load(generated,allow_pickle=False) as replay:
   for k in ('median','difference','target_xy'):
    assert np.allclose(img[k],replay[k],rtol=1e-9,atol=1e-9)
# Cross-check the photometry underlying the secondary-period figures.
for oid,counts in [('766204400015360',[1457,1128]),('658204100013603',[362,223])]:
 for band,n in zip(['r','g'],counts):
  v=pd.read_csv(R/f'data/secondary_periods/{oid}_ztf_{band}.csv')
  assert len(v)==n and v.phase.between(0,1,inclusive='left').all()
  assert np.allclose(v.mag-v.primary_and_mean,v.secondary_isolated_mag)
for band,n in [('r',1164),('g',1076),('i',160)]:
 v=pd.read_csv(R/f'data/eclipse_signal/ztf_{band}.csv');assert len(v)==n
 assert np.allclose(v.mag-v.primary_and_mean,v.secondary_isolated)
for sector,n in [(14,1237),(40,3917),(74,11268)]:
 v=pd.read_csv(R/f'data/eclipse_signal/tess_s{sector}.csv');assert len(v)==n
 assert np.allclose(v.secondary_isolated-v.secondary_model,v.residual)
subprocess.run([sys.executable,'check_esmer.py'],cwd=R/'evidence',check=True)
print('Verified measured contrasts, independent timing fits, secondary-signal photometry, and published timing-table comparisons for the 18-source release.')
