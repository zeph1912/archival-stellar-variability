from pathlib import Path
import os,sys,subprocess,concurrent.futures,argparse
R=Path(__file__).resolve().parent
p=argparse.ArgumentParser(description="Reproduce the 18-source variability report from bundled observations.")
p.add_argument('--jobs',type=int,default=1);p.add_argument('--figures-only',action='store_true');a=p.parse_args()
os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
if not a.figures_only:
 def run(d):
  print('Analysis:',d.name,flush=True)
  subprocess.run([sys.executable,'reproduce.py'],cwd=d,check=True)
 with concurrent.futures.ThreadPoolExecutor(max_workers=a.jobs) as ex:list(ex.map(run,sorted((R/'analysis').iterdir())))
 for name in ['eclipse_signal','eclipse_timing','changing_maxima','secondary_periods']:
  subprocess.run([sys.executable,f'export_{name}.py'],cwd=R,check=True)
for script in ['make_figures.py','verify.py']:
 subprocess.run([sys.executable,script],cwd=R,check=True)
