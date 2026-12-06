from pathlib import Path
import os,sys,json,subprocess,shutil
ROOT=Path(__file__).resolve().parent
os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
(ROOT/'results').mkdir(exist_ok=True)
(ROOT/'logs').mkdir(exist_ok=True)
for p in (ROOT/'inputs').glob('*'):
    shutil.copy2(p,ROOT/'results'/p.name)
commands=[['src/analysis.py'], ['src/diagnostics.py'], ['src/make_figure.py'], ['src/verify.py'], ['src/compare_reference.py'], ['src/catalogue_check.py']]
for command in commands:
    print('Running',command[0],flush=True)
    subprocess.run([sys.executable,*command],cwd=ROOT,check=True)
