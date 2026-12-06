from pathlib import Path
import json,numpy as np,pandas as pd
ROOT=Path(__file__).resolve().parent
DATA=ROOT/'data/eclipse_signal';DATA.mkdir(exist_ok=True)
def read(path):return json.loads(path.read_text())
def save(name,rows):pd.DataFrame(rows).to_csv(DATA/name,index=False)

r=ROOT/'analysis/eclipse/results'
x=read(r/'ztf_analysis.json');models={}
p=np.linspace(0,1,1001);H=np.column_stack([v for k in range(1,7) for v in (np.sin(2*np.pi*k*p),np.cos(2*np.pi*k*p))])
for band in ['r','g','i']:
    d=pd.read_csv(r/(band+'_fit.csv'));d.to_csv(DATA/('ztf_'+band+'.csv'),index=False)
    models['ztf_'+band]={'phase':p.tolist(),'model':(H@np.array(x[band]['coeff_secondary_mag'])).tolist()}
for s in [14,40,74]:
    d=pd.read_csv(r/f'tess_s{s}_fit.csv');d.to_csv(DATA/f'tess_s{s}.csv',index=False)
    z=np.load(r/f'tess_s{s}_test_input.npz');frequency=float(z['frequency']);dt=float(np.median(z['exposure_days']))
    hh=H*np.repeat(np.sinc(np.arange(1,7)*frequency*dt),2)[None,:]
    raw=hh@z['coeff'];amp=float(np.dot(d.secondary_template,d.secondary_model)/np.dot(d.secondary_template,d.secondary_template))
    models[f'tess_s{s}']={'phase':p.tolist(),'model':(amp*raw).tolist(),'exposure_days':dt}
(DATA/'models.json').write_text(json.dumps(models))
assert [len(pd.read_csv(DATA/('ztf_'+b+'.csv'))) for b in ['r','g','i']]==[1164,1076,160]
assert abs(x['r']['p2_h']-14.707546208725619)<1e-6
print('Exported and checked six figure panels.')
