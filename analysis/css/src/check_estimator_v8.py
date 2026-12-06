"""Actual-sampling checks for CSS J050120.9+294825; not false-alarm calibration."""
from tess_validation_v6 import *

if __name__=='__main__':
    oid=658204400013719;row=next(r for r in json.loads((ROOT/'results/v8_selection_frozen.json').read_text())['rows'] if r['objectid']==oid)
    f=row['linear']['f'];row=dict(row,fref=f);ref=prepare(ROOT/f'raw/tess/{oid}_s19.fits',row,1.5);coef=ref[4]
    centres=reference_centres(coef*np.repeat(np.sinc(np.arange(1,13)*f*ref[3]),2));data=[]
    for sec in [19,43,44,71]:
        t,y,e,cad,_,xy=prepare(ROOT/f'raw/tess/{oid}_s{sec}.fits',row,1.5);data.append((sec,t,e,cad))
    out=[]
    for q in [0.,-.0034,.0034]:
        groups=[[],[]]
        for sec,t,e,cad in data:
            nodes,weights=np.polynomial.legendre.leggauss(16);syn=np.zeros(len(t))
            for node,w in zip(nodes,weights):
                tt=t+node*cad/2;ph=f*(tt-T0)+q*((tt-T0)/1000)**2
                X=np.column_stack([v for k in range(1,13) for v in (np.sin(2*np.pi*k*ph),np.cos(2*np.pi*k*ph))]);syn+=w/2*(1+X@coef)
            for k,c in enumerate(centres):groups[k].append(dict(local(t,syn,e,f,cad,c,.12,6,True),sector=sec))
        ans={'q_injected':q,'expected_pdot_s_year':-2*q/f**2/1e6*365.25*86400,'groups':groups,'fits':[timing_fit(g,f) for g in groups]}
        out.append(ans);(ROOT/'results/v8_13719_estimator_checks.json').write_text(json.dumps(out,indent=2));print(q,ans['expected_pdot_s_year'],[(z['pdot_s_year'],z['quadratic']['chi']) for z in ans['fits']],flush=True)
