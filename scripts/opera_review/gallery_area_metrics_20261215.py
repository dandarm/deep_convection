"""Read-only per-video geometric metrics for the sortable OPERA/RDT gallery.

Each displayed mask is sampled on the same 2-km equal-area OPERA lattice inside
the video crop. The lattice may extend beyond the radar rectangle: valid RDT
positive evidence there still belongs to the union; it never becomes a radar
negative. No bounding box, hull or closing connects disjoint positive regions.
"""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ.setdefault(k,'1')
import json,time,sqlite3,hashlib,argparse
from pathlib import Path
from functools import lru_cache
import numpy as np
import pandas as pd
from pyproj import Transformer
import full_archive_rdt_worker_20261214 as w
from archive_json_retry_20261215 import install,read_retry
install()
ROOT=w.ROOT;OUT=ROOT/'render';DB=ROOT/'gallery_area_metrics.sqlite3'
CONFIG=dict(version=1,domain='entire displayed 96x96 native SEVIRI crop',
            lattice='native OPERA LAEA, 2 km, pixel-centre quadrature (4 km2 per pixel)',
            rdt_classes=[2,3,4,5,6],rdt_validity='valid_observation, exactly as displayed contours',
            radar='canonical selected QI>0.5 50/40 mask at membership>=0.5, exactly as displayed',
            disjoint_union=True,temporal='compute every frame first, then maximum or mean',
            interpretation='geometric areas of displayed positive evidence; unknown is not a negative label')
FIELDS=['radar_area','rdt_area','intersection_area','union_area','overlap_ratio','iou']

def signature(video):
    e=video['source_event']
    payload=dict(config=CONFIG,source_event=e,start=video['start'],end=video['end'])
    return hashlib.sha256(json.dumps(payload,sort_keys=True).encode()).hexdigest()

@lru_cache(maxsize=3)
def geometry(key):return dict(np.load(w.source.geometry_path(key)))

@lru_cache(maxsize=12)
def arrays(path):
    for attempt in range(25):
        try:
            with np.load(path) as f:
                result=dict(labels=f['semantic_label'],valid=f['valid'].astype(bool),
                            radar=np.unpackbits(f['radar_mask_packed'],count=2200*1900).reshape(2200,1900).astype(bool),
                            time=str(f['time']))
            return result
        except (PermissionError,FileNotFoundError):
            if attempt==24:raise
            time.sleep(.1)

def masks_metrics(r,c):
    nr,nc,ni=int(r.sum()),int(c.sum()),int((r&c).sum());nu=int((r|c).sum())
    assert nu==nr+nc-ni
    return dict(radar_area=nr*4,rdt_area=nc*4,intersection_area=ni*4,union_area=nu*4,
                overlap_ratio=ni/nr if nr else None,iou=ni/nu if nu else None)

def crop_map(video,g):
    _,extent=w.m.old.event_crop(video['source_event'],g['x'],g['y'],96,w.m.old.check_grid(g['x']),w.m.old.check_grid(g['y']))
    # Sample the full perimeter and add a two-cell margin to its native bounding box.
    u=np.linspace(extent[0],extent[1],129);v=np.linspace(extent[2],extent[3],129)
    x=np.r_[u,u,np.full(len(v),extent[0]),np.full(len(v),extent[1])]
    y=np.r_[np.full(len(u),extent[2]),np.full(len(u),extent[3]),v,v]
    tx=Transformer.from_crs(w.m.old.RSS_CRS,w.m.old.OPERA_CRS,always_xy=True)
    east,north=tx.transform(x,y);ok=np.isfinite(east)&np.isfinite(north)
    r0=int(np.floor(-np.max(north[ok])/2000))-2;r1=int(np.ceil(-np.min(north[ok])/2000))+3
    c0=int(np.floor(np.min(east[ok])/2000))-2;c1=int(np.ceil(np.max(east[ok])/2000))+3
    rr,cc=np.meshgrid(np.arange(r0,r1),np.arange(c0,c1),indexing='ij')
    sx,sy=Transformer.from_crs(w.m.old.OPERA_CRS,w.m.old.RSS_CRS,always_xy=True).transform((cc+.5)*2000,-(rr+.5)*2000)
    inside=np.isfinite(sx)&np.isfinite(sy)&(sx>=extent[0])&(sx<=extent[1])&(sy>=extent[2])&(sy<=extent[3])
    ix=np.rint((sx-g['x'][0])/(g['x'][1]-g['x'][0]));iy=np.rint((sy-g['y'][0])/(g['y'][1]-g['y'][0]))
    inside &= (ix>=0)&(ix<len(g['x']))&(iy>=0)&(iy<len(g['y']))
    ix=np.where(inside,ix,0).astype(np.int32);iy=np.where(inside,iy,0).astype(np.int32)
    radar_inside=inside&(rr>=0)&(rr<2200)&(cc>=0)&(cc<1900)
    return inside,radar_inside,rr,cc,iy,ix

def calculate(video):
    e=video['source_event'];g=geometry(e['grid_key'])
    inside,rinside,rr,cc,iy,ix=crop_map(video,g);rows=[]
    times=pd.date_range(video['start'],video['end'],freq='15min')
    if len(times)!=video['frames']:raise ValueError('Actual video cadence/frame count changed')
    for t in times:
        p=w.sequence_dir(e['full_archive_sequence'])/'frames'/f'{t:%Y%m%dT%H%M}.npz'
        data=arrays(str(p))
        if data['time']!=t.to_pydatetime().isoformat():raise ValueError('Canonical timestamp mismatch')
        radar=np.zeros(inside.shape,bool);radar[rinside]=data['radar'][rr[rinside],cc[rinside]]
        convective=inside&data['valid'][iy,ix]&np.isin(data['labels'][iy,ix],[2,3,4,5,6])
        rows.append(dict(time=t.to_pydatetime().isoformat(),**masks_metrics(radar,convective)))
    summaries={}
    for key in FIELDS:
        values=[row[key] for row in rows if row[key] is not None]
        summaries[key]=dict(max=max(values) if values else None,mean=float(np.mean(values)) if values else None,defined_frames=len(values))
    return dict(event_id=video['event_id'],signature=signature(video),config=CONFIG,frames=rows,summary=summaries,
                crop_lattice_area_km2=int(inside.sum())*4,
                notes='All disjoint convective RDT components in the crop are included; not restricted to the tracked radar component.')

def connect():
    db=sqlite3.connect(DB,timeout=30)
    db.execute('PRAGMA journal_mode=WAL');db.execute('CREATE TABLE IF NOT EXISTS metrics(event_id TEXT PRIMARY KEY,signature TEXT NOT NULL,record TEXT NOT NULL)');db.commit()
    return db

def self_test():
    r=np.array([[1,1,0,0,0]],bool);c=np.array([[0,0,1,1,1]],bool)
    assert masks_metrics(r,c)==dict(radar_area=8,rdt_area=12,intersection_area=0,union_area=20,overlap_ratio=0.,iou=0.)
    c=np.array([[0,1,1,0,0]],bool);s=masks_metrics(r,c)
    assert s['intersection_area']==4 and s['union_area']==12 and s['overlap_ratio']==.5
    empty=np.zeros_like(r);assert masks_metrics(empty,empty)['iou'] is None
    assert masks_metrics(empty,c)['union_area']==8 and masks_metrics(empty,c)['overlap_ratio'] is None
    print('Passed disjoint union, overlapping union, empty-mask and undefined-ratio checks')

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--follow',action='store_true');parser.add_argument('--self-test',action='store_true');parser.add_argument('--limit',type=int);args=parser.parse_args()
    if args.self_test:self_test();return
    lock=w.acquire_file_lock(ROOT/'gallery_metrics.lock');db=connect();errors={};began=time.monotonic()
    try:
        while True:
            existing=dict(db.execute('select event_id,signature from metrics'))
            videos=[read_retry(p) for p in (OUT/'videos').glob('*.json')];videos.sort(key=lambda r:(r['start'],r['event_id']))
            pending=[v for v in videos if existing.get(v['event_id'])!=signature(v)]
            if args.limit:pending=pending[:args.limit]
            for video in pending:
                try:
                    result=calculate(video)
                    db.execute('INSERT OR REPLACE INTO metrics VALUES(?,?,?)',(video['event_id'],result['signature'],json.dumps(result)));db.commit();errors.pop(video['event_id'],None)
                except Exception as exc:errors[video['event_id']]=repr(exc)
                count=db.execute('select count(*) from metrics').fetchone()[0]
                status=dict(stage='calculating',ready=count,total_videos=len(videos),errors=errors,elapsed_s=round(time.monotonic()-began,1))
                w.atomic(ROOT/'gallery_metrics_progress.json',status)
                if count%100==0:print(json.dumps(status),flush=True)
            state=read_retry(ROOT/'progress.json');render=read_retry(ROOT/'render_progress.json')
            done=state['stage'] in ('complete','failed','scan_failed') and render['stage']=='complete'
            count=db.execute('select count(*) from metrics').fetchone()[0]
            w.atomic(ROOT/'gallery_metrics_progress.json',dict(stage='complete' if done or not args.follow else 'following_scan',ready=count,total_videos=len(videos),errors=errors,elapsed_s=round(time.monotonic()-began,1)))
            if done:
                # The renderer may finish before the final derived metric is ready.
                # Publish once more so the completed gallery has no stale empty ranks.
                import sortable_gallery_20261215 as gallery
                gallery.publish(read_retry(ROOT/'selected_events.json'),read_retry(ROOT/'render_rejections.json'),render.get('errors',{}),render['stage'])
            if done or not args.follow:break
            time.sleep(20)
    finally:db.close();lock.close()

if __name__=='__main__':main()
