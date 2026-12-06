"""Detached-eclipse profiles chosen using discovery data only.

The original EW-oriented width .18 is retained in the generic results. For
CSS J050120.9+294825, the visible detached eclipse is better isolated by .12.
These eight alternatives are fixed before the reserved sector is retrieved.
"""
from tess_v7 import *
from summarize_v8 import assess
OID=658204400013719
CONFIGS=[(1,'main',.12,6,True),(1.5,'main',.12,6,True),(2,'main',.12,6,True),
         (1.5,'order4',.12,4,True),(1.5,'order8',.12,8,True),
         (1.5,'narrow',.10,6,True),(1.5,'wide',.14,6,True),(1.5,'no_slope',.12,6,False)]

def measure_ea(row,sectors,reference=19):
    row=dict(row,fref=row['linear']['f']);f=row['fref'];ref=prepare(ROOT/f'raw/tess/{OID}_s{reference}.fits',row,1.5)
    centres=reference_centres(ref[4]*np.repeat(np.sinc(np.arange(1,13)*f*ref[3]),2))
    out={'oid':OID,'fref':f,'centres':centres,'sectors':[],'reference_sector':reference}
    for sec in sectors:
        ss={'sector':sec,'apertures':[]}
        for rad in [1,1.5,2]:
            t,y,e,cad,coef,xy=prepare(ROOT/f'raw/tess/{OID}_s{sec}.fits',row,rad);a={'radius':rad,'n':len(t),'target_xy':xy,'models':{}}
            for rr,label,width,order,slope in CONFIGS:
                if rr==rad:a['models'][label]=[local(t,y,e,f,cad,c,width,order,slope) for c in centres]
            ss['apertures'].append(a)
        out['sectors'].append(ss)
        print(OID,sec,[(p['shift_cycles'],max(p['phase_errors'].values())) for p in ss['apertures'][1]['models']['main']],flush=True)
    return out

if __name__=='__main__':
    val='--validation' in sys.argv;row=next(r for r in json.loads((ROOT/'results/v8_selection_frozen.json').read_text())['rows'] if r['objectid']==OID)
    sectors=[43] if val else [19,44,71]
    for s in sectors:correct(ROOT/f'raw/tess/{OID}_s{s}.fits')
    r=measure_ea(row,sectors);label='validation' if val else 'discovery'
    (ROOT/f'results/v8_13719_ea_{label}.json').write_text(json.dumps(r,indent=2))
    if not val:
        out=assess(r);(ROOT/'results/v8_13719_ea_discovery_components.json').write_text(json.dumps(out,indent=2))
        for co in out['configurations']:print(co['radius'],co['model'],[(k,v['fit'].get('pdot_s_year'),v['fit'].get('pdot_sigma_s_year'),v['fit']['linear']['chi']) for k,v in co['components'].items() if k!='differential'],flush=True)
