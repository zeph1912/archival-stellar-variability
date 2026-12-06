"""TESS-only eclipse-centre fits with independent seasonal eclipse shapes.

The ZTF frequency fixes the cycle numbering, not the timing curvature. Every
sector/eclipse gets its own even polynomial shape and linear local background.
Exposure integration is explicit. The two eclipses are fitted independently.
No ZTF eclipse-template coefficients enter these measurements.
"""
from tess_timing import *
from scipy.signal import find_peaks
from scipy.stats import chi2
MATCH_CADENCE='--cadence-match' in sys.argv

def harmonic(t,f,h,cad):
    ph=2*np.pi*(t-T0)*f
    return np.column_stack([v*np.sinc(k*f*cad) for k in range(1,h+1) for v in (np.sin(k*ph),np.cos(k*ph))])

def prepare(path,row,rad):
    t,fl,er,bg,dist,xy,cad=load(path,row);mask=dist<=rad
    raw=fl[:,mask].sum(axis=1);norm=np.median(raw);assert norm>0
    y=raw/norm;e=np.sqrt((er[:,mask]**2).sum(axis=1))/norm
    if MATCH_CADENCE:
        n=int(round((1800/86400)/cad));assert n>=1 and abs(n*cad-1800/86400)<1e-6
        if n>1:
            # Average complete consecutive exposure groups only; never bridge
            # a missing cadence or a quality-flag gap.
            seg=np.cumsum(np.r_[0,np.diff(t)>1.1*cad]);groups=[]
            for k in np.unique(seg):
                ix=np.flatnonzero(seg==k);m=len(ix)//n
                if m:groups.extend(ix[:m*n].reshape(m,n))
            ix=np.array(groups);t=t[ix].mean(axis=1);y=y[ix].mean(axis=1);e=np.sqrt((e[ix]**2).sum(axis=1))/n;bg=bg[ix].mean(axis=1);cad*=n
    f=row['fref'];N=nuisance(t,bg);W=harmonic(t,f,12,cad);X=np.c_[N,W]
    w=1/np.maximum(e,np.median(e)/4)
    for _ in range(4):
        c,b,res=solve(X,y,w);sig=max(np.median(e),1.4826*np.median(abs(res-np.median(res))))
        w=1/np.sqrt(e*e+sig*sig)*(5/(4+(res/sig)**2))**.5
    return t,y-N@b[:N.shape[1]]+1,e,cad,b[-24:],xy

def reference_centres(coef):
    ph=np.arange(20000)/20000
    curve=np.column_stack([z for k in range(1,13) for z in (np.sin(k*2*np.pi*ph),np.cos(k*2*np.pi*ph))])@coef
    peaks,_=find_peaks(-np.r_[curve,curve,curve]);peaks=peaks[(peaks>=len(ph))&(peaks<2*len(ph))]-len(ph)
    peaks=sorted(peaks,key=lambda j:curve[j]);a=peaks[0]
    b=next(j for j in peaks[1:] if abs((ph[j]-ph[a]+.5)%1-.5)>.2)
    return [float(ph[a]),float(ph[b])]

def local(t,y,e,f,cad,centre,halfwidth=.18,order=6,slope=True):
    phase=f*(t-T0);x=(phase-centre+.5)%1-.5;keep=abs(x)<halfwidth
    t,y,e,x=t[keep],y[keep],e[keep],x[keep]
    powers=[0]+([1] if slope else [])+list(range(2,order+1,2))
    def mat(shift):
        # Analytic exposure-averaged polynomial powers.
        a=(x-shift-f*cad/2)/halfwidth;b=(x-shift+f*cad/2)/halfwidth
        return np.column_stack([(b**(k+1)-a**(k+1))/((k+1)*f*cad/halfwidth) for k in powers])
    w=1/np.maximum(e,np.median(e)/4)
    for it in range(5):
        grid=np.linspace(-.04,.04,41);vals=[solve(mat(s),y,w)[0] for s in grid];j=int(np.argmin(vals));bounds=(grid[max(0,j-1)],grid[min(len(grid)-1,j+1)])
        z=minimize_scalar(lambda s:solve(mat(s),y,w)[0],bounds=bounds,method='bounded',options={'xatol':1e-10})
        c,b,res=solve(mat(z.x),y,w)
        if it<4:
            sig=max(np.median(e),1.4826*np.median(abs(res-np.median(res))))
            w=1/np.sqrt(e*e+sig*sig)*(5/(4+(res/sig)**2))**.5
    X=mat(z.x);der=(mat(z.x+1e-6)-mat(z.x-1e-6))@b/2e-6
    A=X*w[:,None];dp=der*w-A@np.linalg.lstsq(A,der*w,rcond=None)[0];errors={}
    for days in [.5,1,2,5]:
        labels=np.floor((t-t.min())/days).astype(int);levels=np.unique(labels)
        scores=np.array([np.sum(dp[labels==j]*res[labels==j]*w[labels==j]) for j in levels])
        se=np.sqrt(np.sum(scores*scores)*len(levels)/max(1,len(levels)-1)*len(t)/(len(t)-X.shape[1]-1))/np.sum(dp*dp)
        errors[str(days)]=float(se)
    epoch=float(np.sum(t*dp*dp)/np.sum(dp*dp))
    return {'shift_cycles':float(z.x),'epoch_bmjd_tdb':epoch,'phase_errors':errors,'n':len(t),'window_halfwidth':halfwidth,'even_polynomial_order':order,'free_linear_background':slope,'boundary':bool(abs(z.x)>.038),'coefficients':b.tolist(),'residual_mad':float(1.4826*np.median(abs(res-np.median(res))))}

def timing_fit(points,f):
    t=np.array([p['epoch_bmjd_tdb'] for p in points]);y=np.array([p['shift_cycles'] for p in points]);e=np.array([max(p['phase_errors'].values()) for p in points]);x=(t-T0)/1000
    X=np.c_[np.ones(len(t)),x,x*x];out={}
    for name,n in [('linear',2),('quadratic',3)]:
        A=X[:,:n]/e[:,None];b=np.linalg.lstsq(A,y/e,rcond=None)[0];cov=np.linalg.inv(A.T@A);res=y-X[:,:n]@b;c=float(np.sum((res/e)**2));dof=len(t)-n
        out[name]={'beta':b.tolist(),'covariance':cov.tolist(),'chi':c,'dof':dof,'residual_cycles':res.tolist()}
    q=-out['quadratic']['beta'][2];se=np.sqrt(out['quadratic']['covariance'][2][2]);gain=out['linear']['chi']-out['quadratic']['chi']
    out.update(q_phase=float(q),q_sigma=float(se),pdot_s_year=float(-2*q/f**2/1e6*365.25*86400),pdot_sigma_s_year=float(2*se/f**2/1e6*365.25*86400),delta_chi=float(gain),p_conditional=float(chi2.sf(max(0,gain),1)),warning='Conditional shape/cluster errors; sector systematics and discovery selection are not a universal false-alarm calibration.')
    return out

def main():
    rows=json.loads((ROOT/'results/timing_followup_frozen.json').read_text());final={r['objectid']:r for r in json.loads((ROOT/'results/final_timing_fits.json').read_text())};out=[]
    for row in rows:
        oid=row['objectid'];row['fref']=final[oid]['models']['h8_flex2']['quadratic']['f']
        paths=sorted((ROOT/'raw/tess').glob(f'{oid}_s*.fits'));discovery_only='--discovery-only' in sys.argv
        if discovery_only and oid==657201400029712:paths=[p for p in paths if int(p.stem.split('_s')[1]) in [19,59,73]]
        reference=ROOT/f'raw/tess/{oid}_s19.fits';centres=reference_centres(prepare(reference,row,1.5)[4]);sectors=[]
        width=.18 if oid==610215300000743 else .12
        configs=[('main',width,6,True),('order4',width,4,True),('order8',width,8,True),('narrow',width*.8,6,True),('wide',width*1.15,6,True),('no_slope',width,6,False)]
        for path in paths:
            sec=int(path.stem.split('_s')[1]);ss={'sector':sec,'apertures':[]}
            for rad in [1,1.5,2]:
                t,y,e,cad,coef,xy=prepare(path,row,rad);a={'radius':rad,'n':len(t),'target_xy':xy,'models':{}}
                for label,ww,order,slope in configs:
                    if rad!=1.5 and label!='main':continue
                    a['models'][label]=[local(t,y,e,row['fref'],cad,c,ww,order,slope) for c in centres]
                ss['apertures'].append(a)
            sectors.append(ss);print(oid,sec,'centres',centres,'main',[(v['shift_cycles'],max(v['phase_errors'].values())) for v in ss['apertures'][1]['models']['main']],flush=True)
        result={'oid':oid,'fref':row['fref'],'reference_centres':centres,'cadences_matched_to_1800s':MATCH_CADENCE,'sectors':sectors,'timing':[]}
        for rad in [1,1.5,2]:
            for label,*_ in configs:
                if rad!=1.5 and label!='main':continue
                groups=[[next(a for a in s['apertures'] if a['radius']==rad)['models'][label][k] for s in sectors] for k in [0,1]]
                fits=[timing_fit(g,row['fref']) for g in groups]
                # Conservative perfectly correlated error bound for the mean.
                common=[{'epoch_bmjd_tdb':(a['epoch_bmjd_tdb']+b['epoch_bmjd_tdb'])/2,'shift_cycles':(a['shift_cycles']+b['shift_cycles'])/2,'phase_errors':{k:(a['phase_errors'][k]+b['phase_errors'][k])/2 for k in a['phase_errors']}} for a,b in zip(*groups)]
                result['timing'].append({'radius':rad,'model':label,'primary':fits[0],'secondary':fits[1],'common':timing_fit(common,row['fref'])})
        result['time_standard']='Approximate target BJD_TDB; geocentric correction substituted for CCD-centre correction; remaining spacecraft light-time bound 1.5 seconds';out.append(result);suffix=('_discovery' if discovery_only else '')+('_matched_cadence' if MATCH_CADENCE else '');(ROOT/f'results/tess_local_eclipses{suffix}.json').write_text(json.dumps(out,indent=2));print('TIMING',oid,[(z['radius'],z['model'],[(k,round(z[k]['pdot_s_year'],5),round(z[k]['pdot_sigma_s_year'],5)) for k in ['primary','secondary','common']]) for z in result['timing']],flush=True)

if __name__=='__main__':main()
