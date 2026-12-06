"""Recompute the central v6 result from raw files and preserved selection records.

Network-free. Keep the originally saved prediction parameters unchanged: their
timestamp and predictions are part of the audit, not products to overwrite.
Set OPENBLAS_NUM_THREADS=1 and OMP_NUM_THREADS=1 for deterministic arithmetic.
"""
import sys,json,subprocess
from pathlib import Path
from tess_validation_v6 import run
from phase_models_v6 import convert,clean,pd,arr,model,frozen_compare
from summarize_gsc_v6 import combined,ztf_test
from assess_predictions_v6 import assess
ROOT=Path(__file__).resolve().parents[1]

def script(name):subprocess.run([sys.executable,str(ROOT/'src'/name)],check=True)

def main():
    script('make_tess_time_correction.py')
    rows=json.loads((ROOT/'results/v6_followup_frozen.json').read_text())['rows'];splits=json.loads((ROOT/'results/v6_tess_split_frozen.json').read_text())['targets']
    oid=658204200002564;row=next(r for r in rows if r['objectid']==oid);sp=next(r for r in splits if r['oid']==oid)
    # Preserve original response bytes. The two g streams share a single raw
    # server response but retain separate field-specific light-curve identities.
    g=pd.read_csv(ROOT/'raw/catalogs/658204200002564_gonly.txt');streams=[(oid,'r',pd.read_csv(ROOT/f'raw/ztf/{oid}_id.csv')),
      (657201100017914,'r',pd.read_csv(ROOT/'raw/ztf/657201100017914_id.csv'))]
    streams += [(int(i),'g',d) for i,d in g.groupby('oid')]
    rm=None;gm=[]
    for bid,band,raw in streams:
        d=convert(clean(raw),row['ra'],row['dec']);d.to_csv(ROOT/f'results/{bid}_{band}_barycentric.csv',index=False);mm={}
        for degree in [1,2,3]:mm[str(degree)]=model([arr(d)],row['linear']['f'],degree,starts=list(mm.values()))
        if bid==oid:
            rm=mm;(ROOT/'results/v6_gsc_r_models.json').write_text(json.dumps(mm,indent=2))
        elif band=='r':(ROOT/'results/v6_gsc_extra_r_models.json').write_text(json.dumps(mm,indent=2))
        else:gm.append({'oid':bid,'n':len(d),'models':mm,'frozen_r_phase_chi':frozen_compare([arr(d)],rm)})
    (ROOT/'results/v6_gsc_g_models.json').write_text(json.dumps(gm,indent=2))
    disc=[]
    for s in [v for v in splits if v['oid']==oid]:disc.append(run(next(r for r in rows if r['objectid']==s['oid']),s,False))
    (ROOT/'results/v6_tess_local_discovery.json').write_text(json.dumps(disc,indent=2))
    val=run(row,sp,True);(ROOT/'results/v6_tess_local_validation.json').write_text(json.dumps([val],indent=2))
    extra=run(row,dict(sp,validation=[43,86]),True);extra['role']='Exploratory follow-up selected after seeing reserved-sector prediction failures';(ROOT/'results/v6_gsc_extra_timing.json').write_text(json.dumps(extra,indent=2))
    frozen=json.loads((ROOT/'results/v6_gsc_prediction_frozen.json').read_text())
    out={'oid':oid,'fref':frozen['fref'],'fit_parameters_updated_using_reserved_data':False,'tests':assess(frozen,val)}
    (ROOT/'results/v6_gsc_reserved_validation.json').write_text(json.dumps(out,indent=2))
    ztf_test(combined())
    if '--extended' in sys.argv:
        script('check_estimator_v6.py');script('pixels_v6.py')
    print('Core v6 results reproduced from raw photometry. Original frozen predictions retained.',flush=True)
if __name__=='__main__':main()
