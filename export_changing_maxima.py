from pathlib import Path
import json,numpy as np,pandas as pd
ROOT=Path(__file__).resolve().parent
DATA=ROOT/'data/changing_maxima';DATA.mkdir(exist_ok=True)
def read(path):return json.loads(path.read_text())
def save(name,rows):pd.DataFrame(rows).to_csv(DATA/name,index=False)

r=ROOT/'analysis/maxima/results';x=read(r/'findings.json');sel={a['oid']:a['status'] for a in read(r/'final_selection.json')['rows']};annual=[];tess=[];summary=[]
for a in x:
    oid=a['oid']
    if sel[oid]!='preferred_observational_candidate':continue
    summary.append({k:a[k] for k in ['oid','name','ra','dec','period_hours','g_delta_chronological_mag','g_delta_se_mag','r_delta_mag','r_delta_se_mag'] }|{'status':sel[oid],'year_earlier':min(a['ztf_years_chronological']),'year_later':max(a['ztf_years_chronological']),'tic':a['tic']['ID']})
    z=read(r/f'{oid}_ztf.json')
    for band in ['g','r']:
        v=z['bands'][band]['models']['main']
        for year,delta,se in zip(v['years'],v['annual_delta'],v['annual_se']):annual.append(dict(oid=oid,band=band,year=year,contrast_mag=delta,error_mag=se))
    for s in read(r/f'{oid}_tess.json')['sectors']:
        v=s['models']['main'];tess.append(dict(oid=oid,sector=s['sector'],start_utc=s['start_utc'],end_utc=s['end_utc'],contrast_ratio=v['contrast_ratio'],error_ratio=v['se'],second_harmonic_snr=v['second_harmonic_snr']))
save('source_summary.csv',summary);save('annual_maxima.csv',annual);save('tess_contrasts.csv',tess)
assert sum(a['status']=='preferred_observational_candidate' for a in summary)==12
assert len(summary)==12 and len(tess)==24
print('Exported annual contrasts and two TESS epochs for the twelve reported sources.')
