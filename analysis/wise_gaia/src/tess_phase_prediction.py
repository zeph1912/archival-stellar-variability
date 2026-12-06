"""TESS eclipse phase shifts relative to the ZTF central-frequency template.

Diagnostic added after initial per-sector periods showed sensitivity to shape.
ZTF supplies both timing laws and the eclipse template. TESS phase is measured
per sector with low-harmonic shape, trend, background and amplitude nuisance.
"""
from tess_timing import *
from final_timing import joint,arr
from scipy.stats import chi2

def shape(phase,coef):
    W=np.column_stack([v for k in range(1,9) for v in (np.sin(2*np.pi*k*phase),np.cos(2*np.pi*k*phase))]);mag=W@coef
    return np.power(10.,-.4*mag)

def measure(t,y,e,bg,f,q,coef,cad):
    tm=np.mean(t);z=(t-tm)/1000;N=nuisance(t,bg);phase=f*(t-T0);low=wave(t,f,2,cad)
    N=np.column_stack([N,low,low*((t-tm)/np.ptp(t))[:,None]])
    guess=q*((tm-T0)/1000)**2
    def template(s):
        return np.mean([shape(phase+s+f*x,coef) for x in np.linspace(-cad/2,cad/2,7)],axis=0)
    def mat(s):return np.column_stack([N,template(s)])
    w=1/np.maximum(e,np.median(e)/4)
    for it in range(4):
        opt=minimize_scalar(lambda s:solve(mat(s),y,w)[0],bounds=(guess-.08,guess+.08),method='bounded',options={'xatol':1e-10});c,b,res=solve(mat(opt.x),y,w)
        if it<3:
            sig=max(1.4826*np.median(abs(res-np.median(res))),np.median(e));w=1/np.sqrt(e*e+sig*sig)*(5/(4+(res/sig)**2))**.5
    X=mat(opt.x);der=((mat(opt.x+1e-6)-mat(opt.x-1e-6))@b)/2e-6;A=X*w[:,None];dp=der*w-A@np.linalg.lstsq(A,der*w,rcond=None)[0];errors={}
    for days in [.5,1,2]:
        labels=np.floor((t-t.min())/days).astype(int);un=np.unique(labels);scores=np.array([np.sum(dp[labels==l]*res[labels==l]*w[labels==l]) for l in un]);se=np.sqrt(np.sum(scores*scores)*len(un)/(len(un)-1)*len(t)/(len(t)-X.shape[1]-1))/np.sum(dp*dp);errors[str(days)]=float(se)
    return {'phase':float(opt.x),'expected_quadratic_phase':float(guess),'phase_errors':errors,'amplitude_scale':float(b[-1]),'n':len(t),'mean_bmjd_tdb':float(tm),'boundary':bool(abs(opt.x-guess)>.075)},X@b,res

if __name__=='__main__':
    rows=json.loads((ROOT/'results/tess_timing_frozen.json').read_text())['targets'];out=[]
    for row in rows:
        oid=int(row['objectid']);paths=[ROOT/f'results/{oid}_{band}_barycentric.csv' for band in ['r','g']]
        paths=[p for p in paths if p.exists()]
        if len(paths)!=2:continue
        dd={p.name.split('_')[1]:pd.read_csv(p) for p in paths};data=[arr(d) for d in dd.values()];best=joint(data,row['quadratic']['f'],row['quadratic']['q']);linear=joint(data,best['f'],0,drift=False);rt,ry,re=arr(dd['r']);c,b=fit(rt,ry,re,best['f'],best['q']);coef=b[-16:];res={'oid':oid,'ztf_quadratic':best,'ztf_linear':linear,'sectors':[]}
        for path in sorted((ROOT/'raw/tess').glob(f'{oid}_s*.fits')):
            sector=int(path.stem.split('_s')[-1]);t,fl,er,bg,dist,xy,cad=load(path,row);ss={'sector':sector,'apertures':[]}
            for rad in [1,1.5,2]:
                m=dist<=rad;raw=fl[:,m].sum(axis=1);norm=np.median(raw);y=raw/norm;e=np.sqrt(np.sum(er[:,m]**2,axis=1))/norm;v,mod,rr=measure(t,y,e,bg,best['f'],best['q'],coef,cad);v['radius']=rad;ss['apertures'].append(v)
                if rad==1.5:pd.DataFrame({'bmjd_tdb':t,'flux':y,'template_fit':mod,'residual':rr}).to_csv(ROOT/f'results/{oid}_tess_s{sector}_phase.csv',index=False)
            res['sectors'].append(ss)
        for radindex in range(3):
            a=[s['apertures'][radindex] for s in res['sectors']]
            if len(a)<2:continue
            tt=np.array([v['mean_bmjd_tdb'] for v in a]);obs=np.array([v['phase'] for v in a]);err=np.array([max(v['phase_errors'].values()) for v in a]);w=1/err**2
            tests={}
            for name,pred in [('quadratic',best['q']*((tt-T0)/1000)**2),('linear',(linear['f']-best['f'])*(tt-T0))]:
                r=obs-pred;offset=np.sum(r*w)/w.sum();chis=float(np.sum((r-offset)**2*w));tests[name]={'chi':chis,'dof':len(a)-1,'constant_colour_offset':float(offset),'p_conditional':float(chi2.sf(chis,len(a)-1)),'residual_cycles':(r-offset).tolist()}
            res.setdefault('prediction_diagnostics',[]).append({'radius':[1,1.5,2][radindex],'models':tests,'errors':'maximum of 0.5,1,2-day cluster standard errors; ZTF parameter uncertainty not included'})
        res['time_standard']='Approximate target BJD_TDB; geocentric correction substituted for CCD-centre correction; remaining spacecraft light-time bound 1.5 seconds';out.append(res);(ROOT/'results/tess_phase_prediction.json').write_text(json.dumps(out,indent=2));print(oid,res.get('prediction_diagnostics'),flush=True)
