"""Offline regeneration of the central NSVS 6829668 result from raw data.

Frozen selection/prediction records are inputs and are never overwritten.
Run with --extended for sampling, pixel, and joint wild-score checks.
"""
from tess_v7 import *
import subprocess,os
if __name__=='__main__':
    oid=657201400015105;row=next(r for r in json.loads((ROOT/'results/v7_selection_frozen.json').read_text())['rows'] if r['objectid']==oid)
    for sec in [19,43,44,71]:correct(ROOT/f'raw/tess/{oid}_s{sec}.fits')
    for label,sectors in [('discovery',[19,44,71]),('validation',[43])]:
        p=ROOT/f'results/v7_tess_{label}.json';old=json.loads(p.read_text()) if p.exists() else [];new=measure(row,sectors,19);old=[r for r in old if r['oid']!=oid]+[new];p.write_text(json.dumps(old,indent=2))
    scripts=['nsvs_summary_v7.py','nsvs_ztf_v7.py']
    if '--extended' in sys.argv:scripts+=['check_estimator_v7.py','pixels_v7.py','nsvs_pixel_clocks_v7.py','nsvs_score_v7.py']
    for script in scripts:subprocess.run([sys.executable,str(ROOT/'src'/script)],check=True,env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1'),cwd=ROOT)
    print('Central measurements regenerated; frozen prediction chronology retained.',flush=True)
