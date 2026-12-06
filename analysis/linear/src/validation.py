"""Blocked uncertainty, filter checks, and seasonal eclipse timing."""
from analyze import *
from concurrent.futures import ProcessPoolExecutor
from scipy.stats import beta

def boot_job(args):
    data,start,days,seed=args;rng=np.random.default_rng(seed)
    labels=[np.floor((d[0]-58000)/days).astype(int) for d in data];levels=np.unique(np.concatenate(labels));draw=rng.choice(levels,len(levels));ds=[]
    for d,lab in zip(data,labels):
        ix=np.concatenate([np.flatnonzero(lab==l) for l in draw]);ds.append(tuple(a[ix] for a in d))
    z,_=fit(ds,start=start);return z

def score_test(d,days,ntrial=1000000,seed=0):
    data=arrays(d);null,parts=fit([data],drift=False,bracket=True);X,b,r=parts[0];t,y,e=data;X,D=design(t,null['f'],0,8,2,derivs=True);Df=D[0]@b;Dq=D[1]@b
    A=np.column_stack([X,Df])/e[:,None];v=Dq/e;v-=A@lstsq(A,v,lapack_driver='gelsy')[0]
    lab=np.floor((t-58000)/days).astype(int);sc=np.array([np.sum(v[lab==k]*r[lab==k]/e[lab==k]) for k in np.unique(lab)]);obs=abs(sc.sum());rng=np.random.default_rng(seed);n=0
    for k in range(0,ntrial,10000):
        signs=rng.integers(0,2,(min(10000,ntrial-k),len(sc)),dtype=np.int8)*2-1;n+=int(np.sum(abs(signs@sc)>=obs))
    return {'block_days':days,'blocks':len(sc),'trials':ntrial,'exceedances':n,'p_mc':(n+1)/(ntrial+1),'p_upper95':float(beta.ppf(.95,n+1,ntrial-n)),'observed_score':float(obs),'null':null,'selection_allowance_from_input_study':2340,'adjusted_p':min(1,2340*(n+1)/(ntrial+1))}

def season_timing(d,band,joint):
    t,y,e=arrays(d);f=joint['f'];q=joint['q'];X=design(t,f,q,8,2);chi,b,r=regression(X,y,e);ny=annual(t).shape[1];high=b[ny+4*ny:];base_phase=f*(t-T0);quad_phase=(base_phase+q*((t-T0)/1000)**2)%1
    # Find the two eclipse centres from the reference year's full waveform.
    ph=np.linspace(0,1,2000,endpoint=False);full=harmonics(ph,8)@np.r_[b[ny:ny+4],high];p1=ph[np.argmax(full)];dist=abs((ph-p1+.5)%1-.5);other=np.where(dist>.3)[0];p2=ph[other[np.argmax(full[other])]]
    fixedX=design(t,f,q,8,0);_,fixedb,_=regression(fixedX,y,e);fullcoef=fixedb[-16:]
    out=[]
    for year in np.unique(np.floor((t-58119)/365.25).astype(int)):
        ymask=np.floor((t-58119)/365.25).astype(int)==year
        for label,center in [('all',None),('primary',p1),('secondary',p2)]:
            m=ymask.copy()
            if center is not None:m&=abs((quad_phase-center+.5)%1-.5)<.15
            if m.sum()<(25 if center is None else 20):continue
            tt,yy,ee=t[m],y[m],e[m];pp=base_phase[m];N=np.column_stack([np.ones(len(tt)),harmonics(pp,2)])
            def obj(delta,details=False):
                W,D=harmonics(pp+delta,8,True)
                if center is None:
                    temp=W[:,4:]@high;NN=N;chi,bb,rr=regression(NN,yy-temp,ee);deriv=D[:,4:]@high
                else:
                    temp=W@fullcoef;NN=np.column_stack([np.ones(len(tt)),temp]);chi,bb,rr=regression(NN,yy,ee);deriv=D@fullcoef*bb[-1]
                return (chi,bb,rr,deriv,NN) if details else chi
            guess=q*((np.mean(tt)-T0)/1000)**2
            grid=np.linspace(guess-.08,guess+.08,81);idx=int(np.argmin([obj(x) for x in grid]));lo=grid[max(0,idx-1)];hi=grid[min(len(grid)-1,idx+1)];op=minimize_scalar(obj,bounds=(lo,hi),method='bounded',options={'xatol':1e-10});chi,bb,rr,deriv,NN=obj(op.x,True)
            A=NN/ee[:,None];v=deriv/ee;v-=A@lstsq(A,v,lapack_driver='gelsy')[0];H=np.sum(v*v);lab=np.floor(tt);scores=np.array([np.sum(v[lab==n]*rr[lab==n]/ee[lab==n]) for n in np.unique(lab)]);err=np.sqrt(np.sum(scores*scores))/H*np.sqrt(len(tt)/(len(tt)-NN.shape[1]-1))*np.sqrt(len(scores)/(len(scores)-1))
            out.append({'band':band,'year_index':int(year),'kind':label,'n':len(tt),'bmjd_tdb':float(np.mean(tt)),'phase_shift':float(op.x),'oc_min':float(-op.x/f*1440),'oc_error_min':float(err/f*1440),'chi':chi,'eclipse_phase':float(center) if center is not None else None})
    return out

def main():
    data={b:pd.read_csv(OUT/f'ztf_{b}_barycentric.csv') for b in ['r','g','i']};s=json.loads((OUT/'timing_analysis.json').read_text());best=s['joint']['h8_annual2']['quadratic'];ds=[arrays(data[b]) for b in ['r','g']];summary={'bootstrap':{},'scores':[],'leave_one_season_out':[]}
    for days in [1,30]:
        start=time.time();jobs=[(ds,best['x'],days,20261030+days*10000+k) for k in range(400)]
        with ProcessPoolExecutor(max_workers=4) as ex:rows=list(ex.map(boot_job,jobs,chunksize=10))
        pd.DataFrame(rows).drop(columns='x').to_csv(OUT/f'bootstrap_{days}day.csv',index=False);rates=[v['pdot_s_year'] for v in rows];summary['bootstrap'][str(days)]={'n':len(rows),'converged':sum(v['success'] for v in rows),'ci95':np.quantile(rates,[.025,.975]).tolist(),'sigma':float(np.std(rates,ddof=1))};print('BOOT',days,summary['bootstrap'][str(days)],time.time()-start,flush=True);(OUT/'validation.json').write_text(json.dumps(summary,indent=2))
    for band in ['g','i']:
        for strict in [False,True] if band=='g' else [False]:
            d=clean(data[band],True) if strict else data[band]
            for days in [1,30,90]:
                z=score_test(d,days,seed=92030+days+int(strict)*1000+(0 if band=='g' else 10000));z.update(band=band,strict=strict);summary['scores'].append(z);print('SCORE',band,strict,days,z['exceedances'],z['adjusted_p'],flush=True);(OUT/'validation.json').write_text(json.dumps(summary,indent=2))
    years=np.unique(np.concatenate([np.floor((d[0]-58119)/365.25).astype(int) for d in ds]))
    for year in years:
        sub=[]
        for t,y,e in ds:
            m=np.floor((t-58119)/365.25).astype(int)!=year;sub.append((t[m],y[m],e[m]))
        z,_=fit(sub,start=best['x']);summary['leave_one_season_out'].append({'omitted_year_index':int(year),'fit':z})
    rows=[]
    for band in ['r','g']:rows.extend(season_timing(data[band],band,best))
    pd.DataFrame(rows).to_csv(OUT/'seasonal_timing.csv',index=False);(OUT/'validation.json').write_text(json.dumps(summary,indent=2));print('VALIDATION DONE',flush=True)

if __name__=='__main__':main()
