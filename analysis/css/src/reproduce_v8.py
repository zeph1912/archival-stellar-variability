"""Offline recreation of CSS J050120.9+294825 from original public data.

Frozen selection and discovery-only predictions are read-only inputs.
Default: time corrections, all generic/EA profiles, reserved comparison,
independent local generalized-Gaussian models and whole-curve ZTF tests.
--extended also regenerates sampling injections, pixel maps and pixel clocks.
"""
from tess_v7 import *
import subprocess,os,hashlib

if __name__=='__main__':
    oid=658204400013719
    frozen=[ROOT/'results'/n for n in ['v8_selection_frozen.json','v8_tess_plan_frozen.json','v8_prediction_frozen.json']]
    before={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in frozen}
    row=next(r for r in json.loads(frozen[0].read_text())['rows'] if r['objectid']==oid)
    for sec in [19,43,44,71]:correct(ROOT/f'raw/tess/{oid}_s{sec}.fits')
    for label,sectors in [('discovery',[19,44,71]),('validation',[43])]:
        r=measure(row,sectors,19)
        (ROOT/f'results/v8_tess_{label}.json').write_text(json.dumps([r],indent=2))
    commands=[['ea_profile_v8.py'],['ea_profile_v8.py','--validation'],['validate_v8.py','--central-only'],['local_profile_v8.py'],['ztf_clock_v8.py']]
    if '--extended' in sys.argv:commands += [['check_estimator_v8.py'],['pixels_v8.py',str(oid)],['pixel_clocks_v8.py',str(oid)]]
    for command in commands:
        subprocess.run([sys.executable,str(ROOT/'src'/command[0]),*command[1:]],check=True,cwd=ROOT,env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1'))
    after={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in frozen}
    assert before==after,'Frozen records were modified'
    print('Central data regenerated offline; frozen record checksums unchanged.',flush=True)
