"""Fresh local eclipse timings, with exposure matching and recorded splits."""
from tess_validation_v6 import *
from make_tess_time_correction import get_body_barycentric,Time,SkyCoord,c,u
from datetime import datetime,timezone

def correct(path):
    dest=ROOT/f'results/{path.stem}_target_times.npz'
    if dest.exists():return
    with fits.open(path) as h:
        t=h[1].data['TIME'].astype(float)+h[1].header['BJDREFI']+h[1].header.get('BJDREFF',0.)
        tc=h[1].data['TIMECORR'].astype(float);ok=np.isfinite(t)&np.isfinite(tc)
        tt=Time(t[ok]-tc[ok],format='jd',scale='tdb');pos=SkyCoord(h[0].header['RA_OBJ']*u.deg,h[0].header['DEC_OBJ']*u.deg)
        earth=get_body_barycentric('earth',tt);delay=(earth.xyz.T@pos.cartesian.xyz/c).to_value(u.day)
        corrected=np.full(len(t),np.nan);corrected[ok]=t[ok]-tc[ok]+delay-2400000.5
    np.savez_compressed(dest,bmjd_tdb_approx=corrected,delta_seconds=(delay-tc[ok])*86400)

def measure(row,sectors,reference):
    oid=row['objectid'];row=dict(row,fref=row['linear']['f']);f=row['fref']
    ref=prepare(ROOT/f'raw/tess/{oid}_s{reference}.fits',row,1.5)
    centres=reference_centres(ref[4]*np.repeat(np.sinc(np.arange(1,13)*f*ref[3]),2))
    out={'oid':oid,'fref':f,'centres':centres,'sectors':[],'reference_sector':reference}
    for sec in sectors:
        ss={'sector':sec,'apertures':[]}
        for rad in [1,1.5,2]:
            t,y,e,cad,coef,xy=prepare(ROOT/f'raw/tess/{oid}_s{sec}.fits',row,rad)
            a={'radius':rad,'n':len(t),'target_xy':xy,'models':{}}
            for label,width,order,slope in [('main',.18,6,True),('order4',.18,4,True),('order8',.18,8,True),('narrow',.144,6,True),('wide',.207,6,True),('no_slope',.18,6,False)]:
                if rad!=1.5 and label!='main':continue
                a['models'][label]=[local(t,y,e,f,cad,cen,width,order,slope) for cen in centres]
            ss['apertures'].append(a)
        out['sectors'].append(ss)
        print(oid,sec,centres,[(p['shift_cycles'],max(p['phase_errors'].values()),p['boundary']) for p in ss['apertures'][1]['models']['main']],flush=True)
    return out

