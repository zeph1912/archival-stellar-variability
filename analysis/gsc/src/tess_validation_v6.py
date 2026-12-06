"""Independent local eclipse clocks for the new v6 targets.

Uses the v5 estimator without tuning it to the new held-out sectors. All
exposures are matched to 1800 seconds; each eclipse and sector has its own
shape. Frequency is the initial r-screen linear frequency, fixing cycle labels.
"""
from tess_local_eclipses import *
import tess_local_eclipses as le
le.MATCH_CADENCE=True

def run(row,sp,validation=False):
    oid=row['objectid'];row=dict(row,fref=row['linear']['f'])
    reference=ROOT/f"raw/tess/{oid}_s{sp['discovery'][0]}.fits"
    ref=prepare(reference,row,1.5)
    # Locate the minima in the exposure-averaged profile, not a deconvolved
    # 12-harmonic series. At P=0.216 d, k=10 is close to a sinc zero for
    # 1800-second exposures and its deconvolved coefficient rings badly.
    # This change was made using discovery sectors only, before fetching the
    # reserved sectors. The exposure-integrated local fit is unchanged.
    averaged_coef=ref[4]*np.repeat(np.sinc(np.arange(1,13)*row['fref']*ref[3]),2)
    centres=reference_centres(averaged_coef);sectors=[]
    configs=[('main',.18,6,True),('order4',.18,4,True),('order8',.18,8,True),('narrow',.144,6,True),('wide',.207,6,True),('no_slope',.18,6,False)]
    for sec in sp['validation'] if validation else sp['discovery']:
        path=ROOT/f'raw/tess/{oid}_s{sec}.fits';ss={'sector':sec,'apertures':[]}
        for rad in [1,1.5,2]:
            t,y,e,cad,coef,xy=prepare(path,row,rad);a={'radius':rad,'n':len(t),'target_xy':xy,'models':{}}
            for label,width,order,slope in configs:
                if rad!=1.5 and label!='main':continue
                a['models'][label]=[local(t,y,e,row['fref'],cad,c,width,order,slope) for c in centres]
            ss['apertures'].append(a)
        sectors.append(ss);print(oid,sec,'centres',centres,'main',[(p['shift_cycles'],max(p['phase_errors'].values()),p['boundary']) for p in ss['apertures'][1]['models']['main']],flush=True)
    result={'oid':oid,'fref':row['fref'],'reference_centres':centres,'cadence_seconds':1800,'sectors':sectors,'timing':[]}
    if not validation:
        for rad in [1,1.5,2]:
            for label,*_ in configs:
                if rad!=1.5 and label!='main':continue
                groups=[[next(a for a in s['apertures'] if a['radius']==rad)['models'][label][k] for s in sectors] for k in [0,1]]
                fits=[timing_fit(g,row['fref']) for g in groups]
                common=[{'epoch_bmjd_tdb':(a['epoch_bmjd_tdb']+b['epoch_bmjd_tdb'])/2,'shift_cycles':(a['shift_cycles']+b['shift_cycles'])/2,
                         'phase_errors':{k:(a['phase_errors'][k]+b['phase_errors'][k])/2 for k in a['phase_errors']}} for a,b in zip(*groups)]
                result['timing'].append({'radius':rad,'model':label,'primary':fits[0],'secondary':fits[1],'common':timing_fit(common,row['fref'])})
    return result

if __name__=='__main__':
    rows=json.loads((ROOT/'results/v6_followup_frozen.json').read_text())['rows'];splits=json.loads((ROOT/'results/v6_tess_split_frozen.json').read_text())['targets'];val='--validation' in sys.argv
    dest=ROOT/('results/v6_tess_local_validation.json' if val else 'results/v6_tess_local_discovery.json');out=json.loads(dest.read_text()) if dest.exists() else []
    for sp in splits:
        if '--oid' in sys.argv and sp['oid']!=int(sys.argv[sys.argv.index('--oid')+1]):continue
        if any(x['oid']==sp['oid'] for x in out):continue
        row=next(r for r in rows if r['objectid']==sp['oid']);r=run(row,sp,val);out.append(r);dest.write_text(json.dumps(out,indent=2))
        print('TIMING',sp['oid'],[(x['radius'],x['model'],[(k,x[k]['pdot_s_year'],x[k]['pdot_sigma_s_year']) for k in ['primary','secondary','common']]) for x in r['timing']],flush=True)
