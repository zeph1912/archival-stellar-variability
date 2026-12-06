"""Spatial localization diagnostic, not a calibrated PRF contamination probability."""
from tess_validation_v6 import *
from scipy.optimize import least_squares

if __name__=='__main__':
    oid=657201400015105;row=next(r for r in json.loads((ROOT/'results/v7_selection_frozen.json').read_text())['rows'] if r['objectid']==oid)
    row=dict(row,fref=row['linear']['f']);out=[]
    for sec in [19,43,44,71]:
        path=ROOT/f'raw/tess/{oid}_s{sec}.fits';t,flux,err,bg,dist,xy,cad=load(path,row);N=nuisance(t,bg);H=harmonic(t,row['fref'],8,cad);X=np.c_[N,H]
        total=flux[:,dist<=1.5].sum(axis=1);e=np.sqrt((err[:,dist<=1.5]**2).sum(axis=1));w=1/np.maximum(e,np.median(e)/4)
        for _ in range(4):
            cc,b,res=solve(X,total,w);sig=max(np.median(e),1.4826*np.median(abs(res-np.median(res))));w=1/np.sqrt(e*e+sig*sig)*(5/(4+(res/sig)**2))**.5
        B=np.linalg.lstsq(X*w[:,None],flux.reshape(len(t),-1)*w[:,None],rcond=None)[0][-16:]
        ph=np.arange(1000)/1000;hh=np.column_stack([v*np.sinc(k*row['fref']*cad) for k in range(1,9) for v in (np.sin(2*np.pi*k*ph),np.cos(2*np.pi*k*ph))]);wave=hh@b[-16:]
        contrast=hh[np.argmax(wave)]-hh[np.argmin(wave)];im=(contrast@B).reshape(11,11);iy,ix=np.indices(im.shape);cut=dist<2.5
        def residual(z):
            amp,x,y,sx,sy,offset=z;model=amp*np.exp(-.5*((ix-x)**2/sx**2+(iy-y)**2/sy**2))+offset
            return (model-im)[cut]
        z=least_squares(residual,[im.max(),xy[0],xy[1],.8,.8,0],bounds=([0,xy[0]-1,xy[1]-1,.3,.3,-np.inf],[np.inf,xy[0]+1,xy[1]+1,2,2,np.inf])).x
        centre=z[1:3];np.savez_compressed(ROOT/f'results/v7_nsvs_s{sec}_pixels.npz',difference=im,median=np.median(flux,axis=0),target_xy=xy,gaussian_xy=centre)
        r={'sector':sec,'target_xy':xy,'max_pixel_xy':list(map(int,np.unravel_index(np.argmax(im),im.shape)))[::-1],'gaussian_xy':centre.tolist(),'gaussian_offset_pixels':float(np.linalg.norm(centre-xy)),
           'aperture_fractional_peak_to_peak':float(np.ptp(wave)/np.median(total)),
           'limitation':'Gaussian centroid is descriptive; no PRF calibration or formal source-association probability. An equally bright TIC neighbour lies 23.3 arcseconds from the target; test the pixel map and smallest apertures explicitly.'};out.append(r);print(r,flush=True)
    (ROOT/'results/v7_nsvs_pixel_localization.json').write_text(json.dumps(out,indent=2))
