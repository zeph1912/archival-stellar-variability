"""Check observational counts, fitted periods, and exported figure data."""
from pathlib import Path
import os,json,numpy as np,pandas as pd
R=Path(__file__).resolve().parents[1]
RESULTS=Path(os.environ.get('ZTF_RESULTS', str(R/'output/results')))
FD=Path(os.environ.get('ZTF_FIGURE_DATA', str(R/'output/figure_data')))
rows={r['oid']:r for r in json.loads((RESULTS/'reanalysis.json').read_text())};d={r['oid']:r for r in json.loads((RESULTS/'diagnostics.json').read_text())}
for oid,nr,ng,period,amp in [(766204400015360,1457,1128,1.39512913994,.0938015645),(658204100013603,362,223,13.0154427556,.0360108130)]:
 r=rows[oid];assert r['bands']['r']['n']==nr and r['bands']['g']['n']==ng
 assert abs(r['bands']['r']['p2_hours']-period)<1e-7
 assert abs(r['bands']['r']['secondary_amplitude']-amp)<1e-6
 assert r['bootstrap']['converged']==400
 assert abs(d[oid]['g_blind_frequency']-r['bands']['r']['f2'])<1/r['bands']['r']['span_days']
 for band,n in [('r',nr),('g',ng)]:
  f=pd.read_csv(FD/f'{oid}_ztf_{band}.csv');assert len(f)==n;assert np.allclose(f.mag-f.primary_and_mean,f.secondary_isolated_mag,atol=1e-10);assert ((f.phase>=0)&(f.phase<1)).all()
 for c in r['bands'].values():assert min(x['delta_chi_from_best'] for x in c['daily_aliases'])>40
assert len(pd.read_csv(FD/'766204400015360_ps1.csv'))==56
for sector in [19,43]:
 f=pd.read_csv(FD/f'658204100013603_tess_s{sector}.csv');assert np.allclose(f.relative_flux-f.primary_and_trend,f.secondary_isolated,atol=1e-10)
 assert np.allclose(f.relative_flux-f.primary_and_trend-f.secondary_model,f.residual,atol=1e-10)
 assert np.isfinite(f.to_numpy()).all()
assert d[658204100013603]['ps1']['phase_block_tests'][0]['p']>.05
assert all(q['exceedances']==0 for s in d[658204100013603]['tess'] for q in s['phase_tests'])
print('Verified measured periods, counts, aliases, independent recovery, and figure-data arithmetic.')
