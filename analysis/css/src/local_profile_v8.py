"""Independent exposure-integrated eclipse profiles with local baselines.

No global light-curve spline is used for TESS. Each complete primary eclipse
has its own baseline, slope, and depth; its symmetric generalized-Gaussian
width/exponent and centre are shared within a sector. The primary is isolated
from the secondary. This is an investigative cross-check after the reserved
polynomial-profile test, not a second blinded prediction.
"""
from tess_v7 import *
from phase_models_v6 import clean,convert
from scipy.optimize import minimize

OID=658204400013719
NODES,WEIGHTS=np.polynomial.legendre.leggauss(12)

def profile(x,shift,width,beta,exposure):
    return np.exp(-.5*np.abs((x[:,None]+NODES[None,:]*exposure/2-np.asarray(shift).reshape(-1,1))/width)**beta)@(WEIGHTS/2)

def grouped_fit(x,shape,y,w,lab,quadratic=False):
    # Normal equations for independent small baseline/depth regressions.
    X=np.c_[np.ones(len(x)),x,x*x,shape] if quadratic else np.c_[np.ones(len(x)),x,shape]
    g=int(lab.max())+1;k=X.shape[1];ww=w*w
    A=np.empty((g,k,k));b=np.empty((g,k))
    for i in range(k):
        b[:,i]=np.bincount(lab,weights=X[:,i]*y*ww,minlength=g)
        for j in range(k):A[:,i,j]=np.bincount(lab,weights=X[:,i]*X[:,j]*ww,minlength=g)
    coef=np.linalg.solve(A,b[...,None])[...,0];fit=np.sum(X*coef[lab],axis=1);res=y-fit
    return float(np.sum((res*w)**2)),coef,res,X

def raw_series(row,sec,radius=1.5):
    t,fl,er,bg,dist,xy,cad=load(ROOT/f'raw/tess/{OID}_s{sec}.fits',row);mask=dist<=radius
    y=fl[:,mask].sum(axis=1);norm=np.median(y);y/=norm;e=np.sqrt((er[:,mask]**2).sum(axis=1))/norm
    n=int(round((1800/86400)/cad))
    if n>1:
        seg=np.cumsum(np.r_[0,np.diff(t)>1.1*cad]);gg=[]
        for k in np.unique(seg):
            jj=np.flatnonzero(seg==k);m=len(jj)//n
            if m:gg.extend(jj[:m*n].reshape(m,n))
        jj=np.array(gg);t=t[jj].mean(axis=1);y=y[jj].mean(axis=1);e=np.sqrt((e[jj]**2).sum(axis=1))/n;cad*=n
    return t,y,e,cad

def tess_fit(row,sec,centre,quadratic=False):
    f=row['fref'];t,y,e,cad=raw_series(row,sec);ph=f*(t-T0)-centre;cy=np.floor(ph+.5).astype(int);x=ph-cy
    good=abs(x)<.16
    cycles=[k for k in np.unique(cy[good]) if np.sum(good&(cy==k))>=12 and x[good&(cy==k)].min()<-.12 and x[good&(cy==k)].max()>.12]
    keep=good&np.isin(cy,cycles);t,y,e,x,cy=t[keep],y[keep],e[keep],x[keep],cy[keep];_,lab=np.unique(cy,return_inverse=True)
    w=1/np.maximum(e,np.median(e)/4);z=np.array([0.,.05,2.]);bounds=[(-.04,.04),(.01,.13),(.7,8.)]
    def shape(z):return profile(x,z[0],z[1],z[2],f*cad)
    for it in range(4):
        def cost(zz):
            try:return grouped_fit(x,shape(zz),y,w,lab,quadratic)[0]
            except np.linalg.LinAlgError:return 1e100
        starts=[z] if it else [[s,.05,b] for s in [-.005,.005] for b in [2.,4.]]
        runs=[minimize(cost,s,method='Nelder-Mead',bounds=bounds,options={'maxiter':650,'xatol':1e-9,'fatol':1e-6}) for s in starts]
        op=min(runs,key=lambda r:r.fun);z=op.x;chi,b,res,X=grouped_fit(x,shape(z),y,w,lab,quadratic)
        if it<3:
            sig=max(np.median(e),1.4826*np.median(abs(res-np.median(res))));w=1/np.sqrt(e*e+sig*sig)*np.sqrt(5/(4+(res/sig)**2))
    deriv=[]
    for j,step in enumerate([1e-6,1e-6,1e-4]):
        dz=np.zeros(3);dz[j]=step;dd=(shape(z+dz)-shape(z-dz))/(2*step)*b[lab,-1]
        _,_,rr,_=grouped_fit(x,shape(z),dd,w,lab,quadratic);deriv.append(rr*w)
    D=np.array(deriv).T;inv=np.linalg.inv(D.T@D);errors={}
    for label,ll in [('orbit',lab)]+[(str(days),np.floor((t-t.min())/days).astype(int)) for days in [1,2,5]]:
        levels=np.unique(ll);scores=np.array([np.sum(D[ll==k]*(res*w)[ll==k,None],axis=0) for k in levels]);g=len(levels)
        cov=inv@(scores.T@scores)@inv*g/(g-1)*len(t)/(len(t)-len(b)*X.shape[1]-3);errors[label]=float(np.sqrt(max(0,cov[0,0])))
    return {'sector':sec,'shift_cycles':float(z[0]),'epoch_bmjd_tdb':float(np.sum(t*D[:,0]**2)/np.sum(D[:,0]**2)),
        'phase_errors':errors,'width_cycles':float(z[1]),'exponent':float(z[2]),'n':len(t),'complete_eclipses':len(b),'quadratic_local_baseline':quadratic,
        'profile': 'exposure-integrated exp(-0.5*abs((phase-shift)/width)**exponent)',
        'depths':b[:,-1].tolist(),'residual_mad':float(1.4826*np.median(abs(res-np.median(res)))),'success':bool(op.success),
        'boundary':bool(abs(z[0])>.038 or z[1]<.011 or z[1]>.129 or z[2]<.71 or z[2]>7.99)}

def ztf_fit(row,bid,centre,fixed_clock=None,quadratic=False):
    raw=pd.read_csv(ROOT/f'raw/ztf/{bid}_id.csv');d=convert(clean(raw),row['ra'],row['dec']);t=d.bmjd_tdb.to_numpy();mag=d.mag.to_numpy();me=d.magerr.to_numpy();f=row['fref']
    ph=f*(t-T0)-centre;x=(ph+.5)%1-.5;keep=abs(x)<.18;t,x,mag,me=t[keep],x[keep],mag[keep],me[keep]
    year=np.floor((t-58119)/365.25).astype(int);levels,cnt=np.unique(year,return_counts=True);ok=np.isin(year,levels[cnt>=8]);t,x,mag,me,year=t[ok],x[ok],mag[ok],me[ok],year[ok];_,lab=np.unique(year,return_inverse=True)
    y=10**(-.4*(mag-np.median(mag)));e=y*np.log(10)*.4*np.sqrt(me*me+.015**2);w=1/e
    def shape(z):
        df=z[1]/3000 if fixed_clock is None else fixed_clock['f']-f;q=0 if fixed_clock is None else fixed_clock['q']
        shift=z[0]-df*(t-T0)-q*((t-T0)/1000)**2
        return profile(x,shift,z[2],z[3],30/86400*f)
    bounds=[(-.04,.04),(-.15,.15),(.01,.13),(.7,8.)]
    def cost(z):
        try:return grouped_fit(x,shape(z),y,w,lab,quadratic)[0]
        except np.linalg.LinAlgError:return 1e100
    # A frozen clock has no free frequency. Remove that dimension from the
    # optimizer instead of leaving an unused, flat parameter direction.
    expand=(lambda a: np.array([a[0],0.,a[1],a[2]])) if fixed_clock is not None else (lambda a: np.asarray(a))
    active_bounds=[bounds[i] for i in [0,2,3]] if fixed_clock is not None else bounds
    starts=[[s,.05,b] if fixed_clock is not None else [s,0,.05,b] for s in [-.003,.003] for b in [2.,4.]]
    runs=[minimize(lambda a:cost(expand(a)),start,method='Nelder-Mead',bounds=active_bounds,options={'maxiter':900,'xatol':1e-8,'fatol':1e-6}) for start in starts]
    op=min(runs,key=lambda a:a.fun);z=expand(op.x);chi,b,res,X=grouped_fit(x,shape(z),y,w,lab,quadratic)
    return {'oid':bid,'n':len(t),'years':len(b),'chi':chi,'parameters':z.tolist(),'success':bool(op.success),'fixed_clock':fixed_clock,'quadratic_baseline':quadratic,'fitted_f':float(f+z[1]/3000) if fixed_clock is None else fixed_clock['f'],'depths':b[:,-1].tolist()}

if __name__=='__main__':
    row=next(x for x in json.loads((ROOT/'results/v8_selection_frozen.json').read_text())['rows'] if x['objectid']==OID);row=dict(row,fref=row['linear']['f']);d=json.loads((ROOT/'results/v8_13719_ea_discovery.json').read_text());centre=d['centres'][0];out={'oid':OID,'tess':[],'ztf':[]}
    if '--ztf-only' in sys.argv:
        out['tess']=json.loads((ROOT/'results/v8_13719_local_profile.json').read_text())['tess']
    for baseline in ([] if '--ztf-only' in sys.argv else [False,True]):
        pts=[tess_fit(row,s,centre,baseline) for s in [19,43,44,71]];fit=timing_fit(pts,row['fref']);out['tess'].append({'quadratic_baseline':baseline,'points':pts,'fit':fit});print('LOCAL TESS',baseline,[(p['sector'],p['shift_cycles'],max(p['phase_errors'].values()),p['boundary']) for p in pts],fit['pdot_s_year'],fit['pdot_sigma_s_year'],fit['linear']['chi'],fit['quadratic']['chi'],flush=True)
        (ROOT/'results/v8_13719_local_profile.json').write_text(json.dumps(out,indent=2))
    p=next(x for x in json.loads((ROOT/'results/v8_prediction_frozen.json').read_text())['targets'] if x['oid']==OID);b=p['ea_configurations'][1]['fits']['primary']['quadratic']['beta'];clock={'f':row['fref']-b[1]/1000,'q':-b[2]}
    for bid in [658204400013719,658104400009733,610115100000740]:
        for baseline in [False,True]:
            a=ztf_fit(row,bid,centre,None,baseline);b=ztf_fit(row,bid,centre,clock,baseline);out['ztf'].append({'oid':bid,'quadratic_baseline':baseline,'constant':a,'fixed_tess':b,'reduction_fraction':1-b['chi']/a['chi']});print('LOCAL ZTF',bid,baseline,a['chi'],b['chi'],1-b['chi']/a['chi'],flush=True)
            (ROOT/'results/v8_13719_local_profile.json').write_text(json.dumps(out,indent=2))
