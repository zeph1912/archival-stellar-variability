"""Nonlinear variable-projection phase fits and fresh-band validation.

The cubic alternative allows timing curvature to change sign. Annual offsets
and annual low-harmonic terms absorb brightness and broad shape evolution.
Bracketed null frequencies and nested starting points protect comparisons from
spurious narrow local minima. Results are exploratory until replicated.
"""
from final_timing import *

def design3(t,f,q,c,h=8,flex=2):
    year=np.floor((t-58119)/365.25).astype(int); levels=np.unique(year)
    x=(t-T0)/1000; ph=2*np.pi*(f*(t-T0)+q*x*x+c*x*x*x)
    W=np.column_stack([a for k in range(1,h+1) for a in [np.sin(k*ph),np.cos(k*ph)]])
    X=np.column_stack([*[year==k for k in levels],W])
    if flex:X=np.column_stack([X,*[W[:,j]*(year==k) for k in levels[1:] for j in range(2*flex)]])
    return X

def model(data,fref,degree,h=8,flex=2,starts=None):
    def cost(z):
        f=fref+z[0]/3000;q=z[1] if degree>=2 else 0;c=z[2] if degree>=3 else 0
        if abs(z[0])>2 or abs(q)>.3 or abs(c)>.2:return 1e100
        return sum(regression(design3(t,f,q,c,h,flex),y,e)[0] for t,y,e in data)
    starts=starts or []
    if degree==1:
        grid=np.linspace(-1.5,1.5,121);cc=[cost([z]) for z in grid];runs=[]
        for j in np.argsort(cc)[:5]:
            op=minimize_scalar(lambda x:cost([x]),bounds=(grid[max(j-1,0)],grid[min(j+1,120)]),method='bounded',options={'xatol':1e-10})
            runs.append((op.fun,[op.x],op.success))
    else:
        seeds=[]
        for a in starts:seeds.append([(a['f']-fref)*3000,a.get('q',0)]+([a.get('c',0)] if degree==3 else []))
        seeds += [[0,q]+([c] if degree==3 else []) for q in [-.025,0,.025] for c in ([-.006,0,.006] if degree==3 else [0])]
        runs=[]
        for s in seeds:
            op=minimize(cost,s,method='Nelder-Mead',options={'maxiter':500,'xatol':2e-8,'fatol':1e-6})
            runs.append((op.fun,op.x,op.success))
    chi,z,ok=min(runs,key=lambda a:a[0]);f=fref+z[0]/3000;q=z[1] if degree>=2 else 0;c=z[2] if degree>=3 else 0
    return {'f':float(f),'q':float(q),'c':float(c),'chi':float(chi),'success':bool(ok),'h':h,'flex':flex,
            'degree':degree,'n':sum(len(d[0]) for d in data)}

def frozen_compare(data,models,h=8,flex=2):
    out={}
    for name,m in models.items():
        out[name]=sum(regression(design3(t,m['f'],m['q'],m['c'],h,flex),y,e)[0] for t,y,e in data)
    return out

def run(row):
    oid=row['objectid'];raw=pd.read_csv(ROOT/f'raw/ztf/{oid}_cone.csv')
    agg=raw.groupby('oid').agg(ra=('ra','median'),dec=('dec','median'),band=('filtercode','first'),n=('mag','size'))
    agg['sep']=np.hypot((agg.ra-row['ra'])*np.cos(np.deg2rad(row['dec'])),agg.dec-row['dec'])*3600
    bands={'r':oid}
    g=agg[(agg.band=='zg')&(agg.sep<1.5)].sort_values('n',ascending=False)
    if len(g):bands['g']=int(g.index[0])
    out={'objectid':oid,'name':row['vsx_name'],'ra':row['ra'],'dec':row['dec'],'bands':{}}
    for band,bid in bands.items():
        d=convert(clean(raw[raw.oid==bid]),row['ra'],row['dec'])
        d.to_csv(ROOT/f'results/{oid}_{band}_barycentric.csv',index=False)
        if len(d)<100:
            out['bands'][band]={'oid':bid,'n':len(d),'status':'insufficient_sampling','models':{},'checks':{}}
            continue
        models={}; data=[arr(d)]; f0=row['linear']['f']
        for deg in [1,2,3]:
            m=model(data,f0,deg,starts=list(models.values()));models[str(deg)]=m
        checks={}
        for label,h,flex,strict in [('strict',8,2,True),('h4',4,1,False),('h12',12,2,False),('fixed_shape',8,0,False)]:
            dd=convert(clean(raw[raw.oid==bid],strict),row['ra'],row['dec']); ds=[arr(dd)]
            checks[label]={str(deg):model(ds,f0,deg,h,flex,list(models.values())) for deg in [1,2,3]}
        out['bands'][band]={'oid':bid,'n':len(d),'models':models,'checks':checks}
        if band=='g':
            out['g_frozen_r_phase_chi']=frozen_compare(data,out['bands']['r']['models'])
    return out

if __name__=='__main__':
    rows=json.loads((ROOT/'results/v6_followup_frozen.json').read_text())['rows'];dest=ROOT/'results/v6_phase_models.json'
    out=json.loads(dest.read_text()) if dest.exists() else []
    for row in rows:
        oid=row['objectid']
        if any(r['objectid']==oid for r in out) or not (ROOT/f'raw/ztf/{oid}_cone.csv').exists():continue
        r=run(row);out.append(r);dest.write_text(json.dumps(out,indent=2))
        print(oid,[(b,[(k,round(m['chi'],2),round(m['q'],5),round(m['c'],5)) for k,m in v['models'].items()]) for b,v in r['bands'].items()],r.get('g_frozen_r_phase_chi'),flush=True)
