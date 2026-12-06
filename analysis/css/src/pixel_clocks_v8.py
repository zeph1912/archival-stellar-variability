"""Single-pixel and neighbour-avoiding aperture timing sensitivity."""
from tess_v7 import *
from freeze_predictions_v7 import groups
OID=int(sys.argv[1])
def prepare_mask(path,row,mode):
    t,fl,er,bg,dist,xy,cad=load(path,row);iy,ix=np.indices(dist.shape)
    if mode=='nearest':mask=dist==np.min(dist)
    else:
        tic=json.loads((ROOT/f'raw/catalogs/v8_{OID}_tic_wide.json').read_text())['data'];ne=min((x for x in tic if x.get('Tmag') is not None and x['dstArcSec']>5),key=lambda x:x['Tmag'])
        with fits.open(path) as hd:nx,ny=WCS(hd[2].header).world_to_pixel_values(ne['ra'],ne['dec'])
        mask=(dist<=1.5)&(((ix-xy[0])*(nx-xy[0])+(iy-xy[1])*(ny-xy[1]))<=0)
    raw=fl[:,mask].sum(axis=1);norm=np.median(raw);y=raw/norm;e=np.sqrt((er[:,mask]**2).sum(axis=1))/norm
    n=int(round((1800/86400)/cad));assert n>=1 and abs(n*cad-1800/86400)<1e-6
    if n>1:
        seg=np.cumsum(np.r_[0,np.diff(t)>1.1*cad]);gg=[]
        for k in np.unique(seg):
            jj=np.flatnonzero(seg==k);m=len(jj)//n
            if m:gg.extend(jj[:m*n].reshape(m,n))
        jj=np.array(gg);t=t[jj].mean(axis=1);y=y[jj].mean(axis=1);e=np.sqrt((e[jj]**2).sum(axis=1))/n;bg=bg[jj].mean(axis=1);cad*=n
    N=nuisance(t,bg);H=harmonic(t,row['fref'],12,cad);X=np.c_[N,H];w=1/np.maximum(e,np.median(e)/4)
    for _ in range(4):
        cc,b,res=solve(X,y,w);sig=max(np.median(e),1.4826*np.median(abs(res-np.median(res))));w=1/np.sqrt(e*e+sig*sig)*(5/(4+(res/sig)**2))**.5
    return t,y-N@b[:N.shape[1]]+1,e,cad,mask
if __name__=='__main__':
    row=next(x for x in json.loads((ROOT/'results/v8_selection_frozen.json').read_text())['rows'] if x['objectid']==OID);row=dict(row,fref=row['linear']['f']);d=next(x for x in json.loads((ROOT/'results/v8_tess_discovery.json').read_text()) if x['oid']==OID);centres=d['centres'];out=[]
    for mode in ['nearest','away_from_bright_neighbour']:
        gs=[[],[]];masks=[]
        for sec in [19,43,44,71]:
            t,y,e,cad,mask=prepare_mask(ROOT/f'raw/tess/{OID}_s{sec}.fits',row,mode);masks.append({'sector':sec,'pixel_yx':np.argwhere(mask).tolist()})
            for k,c in enumerate(centres):gs[k].append(dict(local(t,y,e,row['fref'],cad,c,(.12 if OID==658204400013719 else .18),6,True),sector=sec))
        common=[{'epoch_bmjd_tdb':(a['epoch_bmjd_tdb']+b['epoch_bmjd_tdb'])/2,'shift_cycles':(a['shift_cycles']+b['shift_cycles'])/2,'phase_errors':{k:(a['phase_errors'][k]+b['phase_errors'][k])/2 for k in a['phase_errors']}} for a,b in zip(*gs)]
        fs={k:timing_fit(g,row['fref']) for k,g in zip(['primary','secondary','common'],gs+[common])};out.append({'mode':mode,'masks':masks,'primary':gs[0],'secondary':gs[1],'common':common,'fits':fs});print(mode,[(k,v['pdot_s_year'],v['pdot_sigma_s_year'],v['linear']['chi'],v['quadratic']['chi']) for k,v in fs.items()],flush=True)
    (ROOT/f'results/v8_{OID}_pixel_clocks.json').write_text(json.dumps(out,indent=2))
