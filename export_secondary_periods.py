from pathlib import Path
import shutil
R=Path(__file__).resolve().parent
out=R/'data/secondary_periods';out.mkdir(exist_ok=True)
for p in (R/'analysis/secondary_periods/output/figure_data').glob('*.csv'):
 shutil.copy2(p,out/p.name)
