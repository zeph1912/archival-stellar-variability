"""Coordinate crossmatches, plus exact prior Marsh2017 measurements."""
from common import *
from astropy.table import Table
from astropy.coordinates import SkyCoord
from astropy import units as u
from lxml import html
def run():
 p=ROOT/'raw/catalogs';cats={}
 for name in ['knote','kleft','zhou']:
  tab=Table.read(p/f'{name}_data.txt',format='ascii.cds')
  if name=='knote':
   ra=(np.array(tab['RAh'])+np.array(tab['RAm'])/60+np.array(tab['RAs'])/3600)*15;dec=(np.array(tab['DEd'])+np.array(tab['DEm'])/60+np.array(tab['DEs'])/3600)*np.where(np.array(tab['DE-'])=='-',-1,1);ids=np.array(tab['KIC']).astype(str)
  else:ra=np.array(tab['RAdeg']);dec=np.array(tab['DEdeg']);ids=np.array(tab['ID']).astype(str)
  cats[name]=dict(coords=SkyCoord(ra*u.deg,dec*u.deg),ids=ids,n=len(tab))
 if (p/'flores2025_positions.json').exists():facts=json.loads((p/'flores2025_positions.json').read_text())
 else:
  tree=html.fromstring((p/'flores_html.txt').read_bytes());table=tree.get_element_by_id('S2.T1');trs=table.xpath('.//tr');facts=[]
  for tr in trs:
   cells=[' '.join(x.itertext()).strip() for x in tr.xpath('./td')]
   if cells and cells[0].startswith('ZTF'):
    sky=SkyCoord(cells[1]+' '+cells[2],unit=(u.hourangle,u.deg));facts.append(dict(id=cells[0],ra=sky.ra.deg,dec=sky.dec.deg))
  assert len(facts)==16,len(facts);save_json(p/'flores2025_positions.json',facts)
 cats['flores']=dict(coords=SkyCoord([r['ra'] for r in facts]*u.deg,[r['dec'] for r in facts]*u.deg),ids=[r['id'] for r in facts],n=len(facts))
 guo=json.loads((p/'guo2026_positions.json').read_text())
 cats['guo2026']=dict(coords=SkyCoord([r['ra'] for r in guo]*u.deg,[r['dec'] for r in guo]*u.deg),ids=[r['tic'] for r in guo],n=len(guo))
 marsh=json.loads((p/'marsh2017_facts.json').read_text())
 out=[]
 for row in ROWS:
  target=SkyCoord(row['ra']*u.deg,row['dec']*u.deg);rr=dict(oid=row['oid'],dedicated_catalogues=[])
  for name,cat in cats.items():
   sep=target.separation(cat['coords']).arcsec;idx=int(np.argmin(sep));rr['dedicated_catalogues'].append(dict(catalogue=name,n=cat['n'],radius_arcsec=10,matched=bool(sep[idx]<10),closest_id=str(cat['ids'][idx]),closest_distance_arcsec=float(sep[idx])))
  rr['marsh2017']=marsh[str(row['oid'])]
  out.append(rr)
 save_json(ROOT/'results/catalogue_crossmatches.json',out)
 print('Dedicated catalogue matches',sum(v['matched'] for r in out for v in r['dedicated_catalogues']),'of',len(ROWS)*len(cats))
 for r in out:
  if r['marsh2017']['matched']:print(r['oid'],r['marsh2017'])
if __name__=='__main__':run()
