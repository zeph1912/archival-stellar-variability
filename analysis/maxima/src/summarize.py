"""Machine-readable findings, explicit gates and material qualifications."""
from common import *
from scipy.stats import chi2
def run():
 cat={r['oid']:r for r in json.loads((ROOT/'results/catalogue_crossmatches.json').read_text())};sens={r['oid']:r for r in json.loads((ROOT/'results/sensitivity.json').read_text())};out=[]
 missing=[]
 for row in ROWS:
  needed=[ROOT/f'results/{row["oid"]}_{suffix}.json' for suffix in ['ztf','tess','novelty_retrieval']]
  if not all(p.exists() for p in needed):
   missing.append(dict(oid=row['oid'],status='not_validated',missing=[p.name for p in needed if not p.exists()]));continue
  oid=row['oid'];z=json.loads((ROOT/f'results/{oid}_ztf.json').read_text());t=json.loads((ROOT/f'results/{oid}_tess.json').read_text());lit=json.loads((ROOT/f'results/{oid}_novelty_retrieval.json').read_text())
  g=z['bands']['g']['models']['main'];r=z['bands']['r']['models']['main'];pg=z['bands']['g']['bootstrap']['p95_upper'];pt=max(t['bootstrap']['p95_upper'],t['comparisons'][0]['student_p']);p=float(min(1,418*chi2.sf(-2*np.log(pg*pt),4)))
  gates={
   'ztf_main_both_z_ge3':all(b['models']['main']['z']>=3 for b in z['bands'].values()),
   'ztf_shared_high_h6_h10_both_z_ge3':all(sens[oid]['bands'][b][m]['z']>=3 for b in ['g','r'] for m in ['shared_high_order6','shared_high_order10']),
   'ztf_adaptive_h6_h8_both_z_ge3_no_boundary':all(v['adaptive']['z']>=3 and not v['adaptive']['boundary'] for b in z['bands'].values() for k,v in b['models'].items() if k in ['main','order6']),
   'ztf_fully_flexible_same_direction':all(b['models']['fully_flexible']['delta']>0 for b in z['bands'].values()),
   'ztf_local_windows_counts_ge6_and_same_direction':all(b['local']['0.1']['valid'] and b['local']['0.1']['delta']>0 for b in z['bands'].values()),
   'tess_main_z_ge3':t['comparisons'][0]['z']>=3,
   'tess_aperture_order_same_direction':all(v['delta']>0 for v in t['comparisons']),
   'tess_adaptive_same_direction_no_boundary':all(v['adaptive_delta']>0 and not v['adaptive_boundary'] for v in t['comparisons']),
   'tess_local_same_direction':all(v['local_delta']>0 for v in t['comparisons']),
   'tess_second_harmonic_snr_ge10_both':all(s['models']['main']['second_harmonic_snr']>=10 for s in t['sectors']),
   'tess_second_harmonic_pixel_localized':all(s['pixel_check']['second_harmonic_max_distance']<=1.5 for s in t['sectors']),
   'separate_conditional_p_le_0p01':pg<=.01 and pt<=.01,
   'fisher_times418_conditional_p_le_0p05':p<=.05,
   'no_dedicated_catalogue_coordinate_match':not any(v['matched'] for v in cat[oid]['dedicated_catalogues']),
   'bibliographic_retrieval_complete':not lit['errors'],
  }
  tic=json.loads((ROOT/f'raw/catalogs/{oid}_tic.json').read_text())['data'];tic=sorted(tic,key=lambda v:v['dstArcSec']);target=tic[0];neighbours=[{k:v.get(k) for k in ['ID','Tmag','dstArcSec','ra','dec']} for v in tic[1:] if v.get('Tmag') is not None and v['Tmag']<=target['Tmag']+3]
  min_extra=min(b['models']['order10']['z'] for b in z['bands'].values());min_linear=min(sens[oid]['bands'][b]['linear_clock']['adaptive']['z'] for b in ['g','r']);flags=[]
  if min_extra<3:flags.append('The extra model with five annually varying harmonics falls below z=3; the fixed-four-harmonic order-10 sensitivity and adaptive peak tests pass.')
  if min_linear<3:flags.append('Suppressing the recorded quadratic phase correction lowers adaptive g significance below z=3; the direction remains the same.')
  if oid in [648216300005098,746212200002436]:flags.append('Crowded TESS field; interpret the cross-survey result together with original ZTF PSF photometry, aperture checks and variable-pixel localization.')
  if oid==796213400006862:flags.append('Marsh et al. (2017) already measured a significant mean-brightness trend. This claim is limited to changing maxima imbalance.')
  rr=dict(**row,period_hours=24/row['f'],ztf_years_chronological=sorted([row['year_low'],row['year_high']]),g_delta_mag=g['delta'],g_delta_se_mag=g['se'],g_delta_chronological_mag=g['delta']*(1 if row['year_high']>row['year_low'] else -1),r_delta_mag=r['delta'],r_delta_se_mag=r['se'],g_n_used=len(pd.read_csv(ROOT/f'results/{oid}_g_quality.csv')),r_n_used=len(pd.read_csv(ROOT/f'results/{oid}_r_quality.csv')),g_z=g['z'],r_z=r['z'],tess_z=t['comparisons'][0]['z'],tess_p95_bootstrap=t['bootstrap']['p95_upper'],g_p95_bootstrap=pg,tess_p_used=pt,conditional_adjusted_p=p,tess_epochs=[{k:s[k] for k in ['sector','start_utc','end_utc','n']} for s in t['sectors']],tic={k:target.get(k) for k in ['ID','Tmag','dstArcSec']},neighbours=neighbours,checks=gates,passes_reconstructed_core_checks=all(gates.values()),sensitivity_flags=flags,extra_h10_flex5_min_z=min_extra,linear_clock_adaptive_min_z=min_linear,novelty_status='No source-specific prior changing-maxima report found in the audited sources; provisional literature novelty, not proof of absolute priority.',known_variable=True,new_period_claim=False)
  out.append(rr);print(oid,'PASS' if all(gates.values()) else 'FAIL',[k for k,v in gates.items() if not v],p,flush=True)
 save_json(ROOT/'results/findings.json',out)
 save_json(ROOT/'results/candidate_disposition.json',dict(results=[dict(oid=r['oid'],core_pass=r['passes_reconstructed_core_checks'],failed_checks=[k for k,v in r['checks'].items() if not v],flags=r['sensitivity_flags']) for r in out],incomplete=missing))
 tab=pd.DataFrame([{k:v for k,v in r.items() if isinstance(v,(str,int,float,bool))} for r in out]);tab.to_csv(ROOT/'results/findings.csv',index=False)
 return out
if __name__=='__main__':run()
