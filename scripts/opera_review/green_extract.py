import render_multispectral_trial10_20261215 as b
from render_multispectral_trial10_20261215 import w,old,style,m,np,pd,sqlite3,json,Path,hashlib
import inspect,sys,h5py
out=b.ROOT/'green100'
out.mkdir(exist_ok=True)
b.OUT=out
def select():
    code=inspect.getsource(b.choose).replace('len(chosen)==10:', 'len(chosen)==100:').replace('len(chosen)!=10:', 'len(chosen)!=100:').replace('ten diagnostic','100 diagnostic')
    exec(code,b.__dict__)
    return b.choose()
def extract(v):
    dst=out/(v['event_id']+'.npz')
    if dst.exists():return
    e=v['source_event']; g=dict(np.load(w.source.geometry_path(e['grid_key'])))
    crop,ce=old.event_crop(e,g['x'],g['y'],96,old.check_grid(g['x']),old.check_grid(g['y']))
    N=480
    x0,x1,y0,y1=ce
    u=(np.arange(N)+.5)/N
    inside,rr,cc=old.indices_on_radar(x0+u*(x1-x0),y1+u*(y0-y1),2000)
    reader=w.SnapshotReader(g,e['grid_key'])
    with sqlite3.connect('file:'+(w.sequence_dir(e['full_archive_sequence'])/'catalog.sqlite3').as_posix()+'?mode=ro',uri=True) as db:
        radar={t:json.loads(r)['radar'] for t,r in db.execute('select time,record from frames where paired=1 and time>=? and time<=?',(v['start'],v['end']))}
    d=dict(ce=ce);rows=[]
    try:
        for i,t in enumerate(w.source.timeline(e)):
            a,valid=reader.load(t); data=style.frame(e,t)
            assert valid[crop].all() and str(data['time'])==t.isoformat()
            d[f'ir{i}']=a[4][crop];d[f'wv{i}']=a[0][crop]
            for k in ('radar','rdt1','rdt2','rdt3','rdt4'):
                pts=data[k+'_points'];off=data[k+'_offsets']
                x=(pts[:,0]-x0)/(x1-x0)*N;y=(y1-pts[:,1])/(y1-y0)*N
                p=np.stack([x,y],axis=1);keep=(x>=-20)&(x<=N+20)&(y>=-20)&(y<=N+20)
                lines=[p[l:r] for l,r in zip(off[:-1],off[1:]) if keep[l:r].any()]
                d[f'{k}{i}']=np.concatenate(lines) if lines else np.empty((0,2))
                d[f'{k}{i}o']=np.cumsum([len(x) for x in lines])
            rec=radar[t.isoformat()];path=Path(rec['path'])
            assert hashlib.sha256(path.read_bytes()).hexdigest()==rec['sha256']
            zm,qm,*_=m.radar_io.metadata(str(path))
            with h5py.File(path) as h:
                raw,qr=[h[k+'/data1/data'][:][rr,cc] for k in ['dataset1','dataset2']]
            z,missing,und=b.raw_decode(raw,zm);q=qr*qm['gain']+qm['offset']
            ok=(q>.5)&(q<=1)&np.isfinite(z)
            for k in ('nodata','undetect'):
                if k in qm:ok &= qr!=qm[k]
            field=np.full(inside.shape,np.nan,np.float32);field[inside]=np.where(ok,z,np.nan)
            d[f'z{i}']=field
            assert np.all(q[ok]>.5)
            rows.append(dict(time=t.isoformat(),lo=float(z[ok].min()) if ok.any() else None,hi=float(z[ok].max()) if ok.any() else None,weak=int((ok&(z<40)).sum()),samples=int(ok.sum()),src=rec))
            m.radar_io.chunk.cache_clear();m.radar_io.payload.cache_clear()
    finally:reader.close()
    assert len(rows)==6
    w.atomic(dst.with_suffix('.json'),rows)
    np.savez_compressed(dst,**d)
    print(v['event_id'],flush=True)
if __name__=='__main__':
    vs=select()
    print(len(vs),m.RDT_PALETTE,flush=True)
    for v in vs[int(sys.argv[1])::int(sys.argv[2])]:extract(v)
