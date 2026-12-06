"""Conservative final shortlist, applied after reviewing all 16 results.

This adds a stricter diagnostic to the recorded core gates. It is not a
preregistered rule. No failed source is rescued or retuned by this step.
"""
from common import *
def run():
 rows=json.loads((ROOT/'results/findings.json').read_text());out=[]
 for r in rows:
  core=r['passes_reconstructed_core_checks'];extra=r['extra_h10_flex5_min_z']>=3
  if not core:status='rejected_by_core_checks'
  elif not extra:status='model_sensitive_candidate_not_counted'
  else:status='preferred_observational_candidate'
  out.append(dict(oid=r['oid'],name=r['name'],status=status,core_pass=core,
   extra_h10_flex5_min_z=r['extra_h10_flex5_min_z'],
   g_delta_mag=r['g_delta_mag'],g_se_mag=r['g_delta_se_mag'],
   years=r['ztf_years_chronological'],flags=r['sensitivity_flags']))
 result=dict(policy='After-the-fact conservative restriction of the core-passing set: require z>=3 in both bands also with ten harmonics and five annually varying harmonics. This is a stricter final sensitivity screen, not a new preregistration.',
  status='Numerically supported source-level observational candidates; literature novelty provisional; no new physical mechanism or new period established.',
  core_pass_count=sum(r['core_pass'] for r in out),preferred_count=sum(r['status']=='preferred_observational_candidate' for r in out),rows=out)
 save_json(ROOT/'results/final_selection.json',result)
 print('Preferred',result['preferred_count'],'core passing',result['core_pass_count'])
 return result
if __name__=='__main__':run()
