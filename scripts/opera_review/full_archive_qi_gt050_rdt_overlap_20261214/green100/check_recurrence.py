import numpy as np, json, h5py
from pathlib import Path
from datetime import datetime,timedelta
from pyproj import Transformer
root=Path(__file__).parent
tr=Transformer.from_crs('+proj=geos +lon_0=9.5 +h=35785831 +a=6378169 +rf=295.488065897014 +units=m +no_defs','+proj=laea +lat_0=55 +lon_0=10 +x_0=1950000 +y_0=-2100000 +datum=WGS84 +units=m',always_xy=True)
rows=[]
for r in json.loads((root/'persistence.json').read_text())['windows']:
    if not r['exact40']:continue
    with np.load(root/(r['id']+'.npz')) as d:
        z=np.stack([d[f'z{i}'] for i in range(6)])
        x0,x1,y0,y1=d['ce']
    y,x=np.where((np.ptp(z,axis=0)==0)&(z[0]>=40)&(z[0]<=95))
    X,Y=tr.transform(x0+(x+.5)*(x1-x0)/480,y1+(y+.5)*(y0-y1)/480)
    keys={(int(-b//2000),int(a//2000)):float(val) for a,b,val in zip(X,Y,z[0,y,x])}
    meta=json.loads((root/(r['id']+'.json')).read_text())
    t=datetime.fromisoformat(meta[0]['time']);base=Path(meta[0]['src']['path']).parents[5]
    paths={m['time']:Path(m['src']['path']) for m in meta}
    for dt in [-7,-2,-1,1,2,7]:
        s=t+timedelta(days=dt)
        paths[s.isoformat()]=base/s.strftime('%Y/%m/%d/OPERA/COMP/OPERA@%Y%m%dT%H%M@0@DBZH_QIND.h5')
    for ts,path in paths.items():
        if not path.exists():continue
        with h5py.File(path) as h:
            vals=[]
            for band in ['dataset1','dataset2']:
                a=h[band+'/what'].attrs;arr=h[band+'/data1/data'][:]
                vals.append([float(arr[k]*a['gain']+a['offset']) for k in keys])
        for (k,v),dbz,q in zip(keys.items(),*vals):
            original=ts in [m['time'] for m in meta]
            same=dbz==v and .5<q<=1
            if original:assert same
            rows.append(dict(event=r['id'],time=ts,cell=k,initial=v,dbz=dbz,qi=q,same=same,original=original))
    print(r['id'],keys,[(a['time'],a['initial']) for a in rows if a['event']==r['id'] and not a['original'] and a['same']],len(paths),sum(p.exists() for p in paths.values()))
(root/'recurrence.json').write_text(json.dumps(rows,indent=2))
