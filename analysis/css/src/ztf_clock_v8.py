"""Apply the discovery-only TESS clock to all three ZTF source streams.

The extra g-field stream was downloaded in a cone but was first modeled after
the TESS prediction was frozen. The original r/g streams contributed selection.
Direct IRSA responses were requested after prediction freezing. The null frequency
is optimized separately in each ZTF stream. No TESS timing parameter is fit
to these data. Waveforms and yearly offsets/low harmonics remain independent.
"""
from phase_models_v6 import *
OID=658204400013719
def stream(bid,row):
    p=ROOT/f'raw/ztf/{bid}_id.csv'
    if p.exists():
        d=convert(clean(pd.read_csv(p)),row['ra'],row['dec']);source='IRSA original response'
    else:
        j=json.loads((ROOT/'raw/ztf/v8_658204400013719_snad.json').read_text())[str(bid)];d=pd.DataFrame(j['lc']);d=d[np.isfinite(d.mjd)&np.isfinite(d.mag)&(d.magerr>0)&(d.magerr<.15)].copy();d['hjd']=d.mjd+2400000.5;d=convert(d,row['ra'],row['dec']);source='SNAD DR24 mirror; server catflags=0'
    d=d.sort_values('bmjd_tdb').drop_duplicates('bmjd_tdb');return d,source
if __name__=='__main__':
    row=next(r for r in json.loads((ROOT/'results/v8_selection_frozen.json').read_text())['rows'] if r['objectid']==OID)
    frozen=next(x for x in json.loads((ROOT/'results/v8_prediction_frozen.json').read_text())['targets'] if x['oid']==OID);co=next(x for x in frozen['ea_configurations'] if x['radius']==1.5 and x['model']=='main')['fits']['primary']['quadratic'];beta=np.array(co['beta']);fm=frozen['fref']-beta[1]/1000;qm=-beta[2]
    points=next(x for x in json.loads((ROOT/'results/v8_13719_summary.json').read_text())['versions']['eclipse_width_012']['configs'] if x['radius']==1.5 and x['model']=='main')['components']['primary']['points'];lo=min(x['epoch_bmjd_tdb'] for x in points);hi=max(x['epoch_bmjd_tdb'] for x in points)
    out={'tess_frozen_clock':{'f':fm,'q':qm,'source':'v8_prediction_frozen.json, discovery sectors 19/44/71, EA primary main timing'},'tess_epoch_range':[lo,hi],'streams':[]}
    for bid,band in [(658204400013719,'r'),(658104400009733,'g'),(610115100000740,'g')]:
        d,source=stream(bid,row);d.to_csv(ROOT/f'results/v8_13719_{bid}_barycentric.csv',index=False);res={'oid':bid,'band':band,'source':source,'n':len(d),'checks':[]}
        for span in ['full','tess_span']:
            dd=d if span=='full' else d[(d.bmjd_tdb>=lo)&(d.bmjd_tdb<=hi)]
            for label,h,flex in [('main',8,2),('h4',4,1),('h12',12,2)]:
                data=[arr(dd)];null=model(data,row['linear']['f'],1,h,flex);chi=regression(design3(data[0][0],fm,qm,0,h,flex),data[0][1],data[0][2])[0]
                res['checks'].append({'span':span,'model':label,'n':len(dd),'null':null,'fixed_tess_clock_chi':chi,'reduction_fraction':1-chi/null['chi']})
            if {'chi','sharp','airmass'}<=set(dd):
                strict=clean(dd,True);ds=[arr(strict)];null=model(ds,row['linear']['f'],1);chi=regression(design3(ds[0][0],fm,qm,0),ds[0][1],ds[0][2])[0];res['checks'].append({'span':span,'model':'strict','n':len(strict),'null':null,'fixed_tess_clock_chi':chi,'reduction_fraction':1-chi/null['chi']})
        own={};data=[arr(d)]
        for deg in [1,2,3]:own[str(deg)]=model(data,row['linear']['f'],deg,starts=list(own.values()))
        res['independent_models']=own;out['streams'].append(res)
        print(bid,len(d),'own',[(k,round(m['q'],6),round(m['c'],6)) for k,m in own.items()],'fixedclock',[(x['span'],x['model'],round(x['reduction_fraction']*100,2)) for x in res['checks']],flush=True)
        (ROOT/'results/v8_13719_ztf_replication.json').write_text(json.dumps(out,indent=2))
