"""Diagnostics added after reconstruction. These do not change target selection."""
from ztf_analysis import *
def run():
 out=[]
 for row in ROWS:
  oid=row['oid'];centres=json.loads((ROOT/f'results/{oid}_ztf.json').read_text())['centre_reconstruction']['centres'];rr=dict(oid=oid,bands={})
  for band in ['g','r']:
   bid=row[f'{band}_id'];d=load_irsa(bid);items={}
   for label,rd,h,flex in [('shared_high_order6',row,6,4),('shared_high_order10',row,10,4),('linear_clock',dict(row,f=row['linear_f'],q=0),8,4),('frequency_minus_1e-6',dict(row,f=row['f']-1e-6),8,4),('frequency_plus_1e-6',dict(row,f=row['f']+1e-6),8,4)]:
    fit=fit_frame(d,rd,h,flex,True);C=annual_vectors(fit,centres);jl,jh=[fit['years'].index(row[k]) for k in ['year_low','year_high']];res=contrast(fit,C[jh]-C[jl]);res['adaptive']=adaptive(fit,row,centres);items[label]=res
   rr['bands'][band]=items
  out.append(rr);print(oid,[(b,round(v['shared_high_order10']['z'],3),round(v['linear_clock']['adaptive']['z'],3)) for b,v in rr['bands'].items()],flush=True)
 save_json(ROOT/'results/sensitivity.json',out)
if __name__=='__main__':run()
