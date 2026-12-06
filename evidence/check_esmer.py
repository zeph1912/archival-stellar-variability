from pathlib import Path
import json,csv,io,numpy as np
ROOT=Path(__file__).resolve().parent
text=(ROOT/'esmer2025_tables.tsv').read_text();tables={}
for chunk in text.split('#Table\t')[1:]:
    name=chunk.split(':',1)[0];lines=[a for a in chunk.splitlines()[1:] if a.strip() and not a.startswith('#')]
    header=lines[0].split('\t');data=[a.split('\t') for a in lines[3:]]
    data=[dict(zip(header,[v.strip() for v in a])) for a in data if len(a)==len(header)]
    tables[name]=data
assert sorted(map(len,tables.values()))==[152,3610,16659]
targets=list(csv.DictReader((ROOT.parent/'findings.csv').open()));out=[]
def separation(ra,dec,rr,dd):
    a,b,c,d=np.radians([ra,dec,rr,dd]);return np.degrees(2*np.arcsin(np.sqrt(np.sin((d-b)/2)**2+np.cos(b)*np.cos(d)*np.sin((c-a)/2)**2)))*3600
for name,data in tables.items():
    assert any(a['TIC']=='142979644' for a in data),'Positive control missing'
    for t in targets:
        exact=[a for a in data if t['tic'] and a['TIC']==t['tic']]
        pos=[a for a in data if a.get('_RA') and a.get('_DE') and separation(float(t['ra_deg']),float(t['dec_deg']),float(a['_RA']),float(a['_DE']))<=10]
        out.append(dict(oid=t['oid'],table=name,rows=len(data),tic_matches=len(exact),position_matches=len(pos),position_check_available=bool(data[0].get('_RA'))))
assert all(a['tic_matches']==a['position_matches']==0 for a in out)
(ROOT/'esmer_matches.json').write_text(json.dumps({'retrieved_utc':'2026-11-12','source':'https://vizier.cfa.harvard.edu/viz-bin/asu-tsv?-source=J/AJ/170/322&-out.all&-out.max=unlimited','match_radius_arcsec':10,'positive_control_tic':142979644,'positive_control_pass':True,'comparisons':out},indent=2))
print('Esmer tables: 152, 3610, 16659 rows; target checks and positive control passed.')
