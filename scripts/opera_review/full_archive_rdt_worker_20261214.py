"""Causal full-domain RDT_original and native-grid OPERA/RDT event screening.

Each worker owns one uninterrupted observation sequence and one SQLite journal.
Only real input boundaries split sequences; no geographic/event preselection.
"""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','BLOSC_NTHREADS'):
    os.environ.setdefault(k,'1')
import sys,json,time,sqlite3,pickle,gzip,hashlib,shutil,argparse
from pathlib import Path
from datetime import datetime
import numpy as np
import pandas as pd
from scipy import ndimage
from scipy.spatial import cKDTree
from pyproj import Transformer

BASE=Path(__file__).parent
sys.path.insert(0,str(BASE))
import render_examples100 as source
m=source.m
ROOT=BASE/'full_archive_qi_gt050_rdt_overlap_20261214'
source.OUT=ROOT/'inventory'
sys.path.insert(0,str(m.REPO/'src'))
from emma_gpm.file_lock import acquire_file_lock

CONFIG=dict(rdt_source='RDT_original',rdt_config=m.scientific_protocol()['rdt_config'],
            qi_comparison='>',qi_threshold=.5,qi_tolerance=0.,radar_core=m.CORE_KW,
            radar_mask_level=.5,min_overlap_fraction=.2,consecutive_overlap_frames=2,
            min_common_rdt_coverage=.95,rdt_convective_native_classes=[2,3,4,5,6],
            rdt_common_validity='valid_observation AND valid_15m_target_mask',
            object_definition='8-connected native OPERA pixels in selected 50/40 envelope; enumerate every component',
            matching='greedy maximum native pixel intersection, then nearest unused centroid within 30 km per 15 min',
            min_object_pixels=1,minimum_area_filter_for_discovery=None,
            area200_duration45='reported separately, not silently imposed on coincidence discovery',
            output_cadence='every paired observation; RDT is evaluated at all real intermediate 5-min RSS slots',
            render=dict(rdt='opaque class contours',radar='opaque green contour above/right; EUMETNET DBZH on IR108 in centre',alpha=1.,btd_limits_k=[-10,10],crop_pixels=96),
            scientific_status='diagnostic RDT-CW-inspired coincidence catalog, not validated convective truth')

def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def atomic(p,v):source.robust_atomic(p,v)
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def sequence_dir(sid,smoke=False):return ROOT/('smoke' if smoke else 'sequences')/f'{sid:04d}'

def mapping(key,g):
    p=ROOT/'inventory/geometries'/f'{key}_opera_mapping.npz'
    if p.exists():return dict(np.load(p))
    xx,yy=np.meshgrid((np.arange(1900)+.5)*2000,-(np.arange(2200)+.5)*2000)
    x,y=Transformer.from_crs(m.old.OPERA_CRS,m.old.RSS_CRS,always_xy=True).transform(xx,yy)
    ix=np.rint((x-g['x'][0])/(g['x'][1]-g['x'][0]));iy=np.rint((y-g['y'][0])/(g['y'][1]-g['y'][0]))
    valid=np.isfinite(ix)&np.isfinite(iy)&(ix>=0)&(ix<len(g['x']))&(iy>=0)&(iy<len(g['y']))
    ix=np.where(valid,ix,0).astype(np.int32);iy=np.where(valid,iy,0).astype(np.int32)
    temp=p.with_name(p.name+f'.{os.getpid()}.part.npz');np.savez_compressed(temp,ix=ix,iy=iy,inside=valid);temp.replace(p)
    return dict(ix=ix,iy=iy,inside=valid)

class SnapshotReader(source.IndexedFrames):
    def load(self,t):
        source.load_index();sid,index,key=source.FRAMES[pd.Timestamp(t).value]
        group,_,_=self.open(sid);ta=group['time'];kind,origin=str(ta.attrs['units']).split(' since ',1)
        multiplier={'seconds':1e9,'minutes':60e9,'hours':3600e9}[kind]
        actual=pd.Timestamp(origin).value+round(float(ta[index])*multiplier)
        if actual!=pd.Timestamp(t).value:raise ValueError('Frozen source timestamp/index changed')
        return super().load(t)

def radar(t):
    p=m.old.radar_path('odyssey',t)
    if not p.exists():raise FileNotFoundError(f'Inventoried radar file disappeared: {p}')
    zm,qm,zc,qc=m.radar_io.metadata(str(p))
    raw=m.radar_io.read_region(str(p),'dataset1/data1/data',(0,2200,0,1900),zc)
    qr=m.radar_io.read_region(str(p),'dataset2/data1/data',(0,2200,0,1900),qc)
    known=np.isfinite(raw)&(raw!=zm['nodata']);und=known&(raw==zm['undetect'])
    z=raw*zm['gain']+zm['offset'];q=qr*qm['gain']+qm['offset']
    known &= und|(np.isfinite(z)&(z>=-100)&(z<=95))
    good=np.isfinite(q)&(q>.5)&(q<=1)
    for k in ('nodata','undetect'):
        if k in qm:good &= qr!=qm[k]
    score=m.strict_qi_envelope(np.where(und,-100,z),known,good)
    selected=known&~und&good&(z>=5)&np.isfinite(score)&(score>=.5)
    assert np.all(q[selected]>.5)
    digest=hashlib.sha256(m.radar_io.payload(str(p))).hexdigest()
    m.radar_io.chunk.cache_clear();m.radar_io.payload.cache_clear()
    return selected,z,dict(path=str(p),sha256=digest,selected_pixels=int(selected.sum()),min_selected_qi=float(q[selected].min()) if selected.any() else None)

def objects(mask,z,rdt,mp):
    lab,n=ndimage.label(mask,structure=np.ones((3,3),bool))
    if n==0:return lab,[]
    counts=np.bincount(lab.ravel(),minlength=n+1)
    common=mp['inside']&rdt['valid_observation'][mp['iy'],mp['ix']]&rdt['valid_15m_target_mask'][mp['iy'],mp['ix']]
    conv=common&(rdt['semantic_label'][mp['iy'],mp['ix']]>=2)
    ccounts=np.bincount(lab[common],minlength=n+1);icounts=np.bincount(lab[conv],minlength=n+1)
    strong=np.bincount(lab[z>=45],minlength=n+1)
    boxes=ndimage.find_objects(lab);points=ndimage.center_of_mass(mask,lab,np.arange(1,n+1))
    peaks=ndimage.maximum(z,lab,np.arange(1,n+1));out=[]
    for i,(bbox,centroid,peak) in enumerate(zip(boxes,points,peaks),1):
        if bbox is None:continue
        coverage=float(ccounts[i]/counts[i]);fraction=float(icounts[i]/ccounts[i]) if ccounts[i] else 0.
        out.append(dict(component=i,cy=float(centroid[0]),cx=float(centroid[1]),bbox=[bbox[0].start,bbox[0].stop,bbox[1].start,bbox[1].stop],
                        radar_km2=int(counts[i])*4,common_radar_km2=int(ccounts[i])*4,intersection_km2=int(icounts[i])*4,
                        overlap_fraction=fraction,common_coverage=coverage,peak_dbz=float(peak),strong_area45_km2=int(strong[i])*4,
                        coincidence=bool(fraction>=.2 and coverage>=.95),strong=bool(strong[i]*4>=200 and peak>=50)))
    return lab,out

def associate(prev_labels,previous,labels,current,dt_minutes):
    if prev_labels is None or not previous or not current or dt_minutes!=15:return {}
    n=int(labels.max())+1;where=(labels>0)&(prev_labels>0)
    encoded=prev_labels[where].astype(np.int64)*n+labels[where]
    u,counts=np.unique(encoded,return_counts=True)
    pairs=sorted([(int(v//n),int(v%n),int(c)) for v,c in zip(u,counts)],key=lambda p:(-p[2],p[0],p[1]))
    prior={p['component']:p for p in previous};now={p['component']:p for p in current}
    used=set();links={}
    for a,b,overlap in pairs:
        if a not in prior or b not in now or a in used or b in links:continue
        distance=np.hypot(prior[a]['cy']-now[b]['cy'],prior[a]['cx']-now[b]['cx'])*2
        if distance<=60:links[b]=prior[a]['track'];used.add(a)
    candidates=[]
    for a,p in prior.items():
        if a in used:continue
        for b,q in now.items():
            if b in links:continue
            dist=np.hypot(p['cy']-q['cy'],p['cx']-q['cx'])*2
            if dist<=30:candidates.append((dist,a,b))
    for _,a,b in sorted(candidates):
        if a not in used and b not in links:links[b]=prior[a]['track'];used.add(a)
    return links

def journal(directory):
    db=sqlite3.connect(directory/'catalog.sqlite3',timeout=30)
    db.executescript('PRAGMA journal_mode=WAL; CREATE TABLE IF NOT EXISTS frames(idx INTEGER PRIMARY KEY,time TEXT UNIQUE,status TEXT,paired INTEGER,record TEXT); CREATE TABLE IF NOT EXISTS objects(time TEXT,track TEXT,record TEXT,PRIMARY KEY(time,track)); CREATE TABLE IF NOT EXISTS events(track TEXT PRIMARY KEY,end_idx INTEGER,eligible INTEGER,record TEXT); CREATE INDEX IF NOT EXISTS eligible_events ON events(eligible);')
    return db

def save_state(directory,state):
    name=f"state_{state['next_index']:08d}.pkl.gz";p=directory/name;temp=p.with_suffix('.part')
    with gzip.open(temp,'wb',compresslevel=1) as f:pickle.dump(state,f,protocol=5)
    temp.replace(p);atomic(directory/'checkpoint.json',dict(file=name,sha256=sha(p),next_index=state['next_index']))
    old=sorted(directory.glob('state_*.pkl.gz'))
    for p in old[:-2]:
        if p.resolve().parent!=directory.resolve():raise ValueError('Checkpoint path escaped sequence directory')
        p.unlink()

def restore(directory,protocol_hash):
    p=directory/'checkpoint.json'
    if not p.exists():return None
    meta=read(p);path=directory/meta['file']
    if sha(path)!=meta['sha256']:raise ValueError('Checkpoint checksum mismatch')
    with gzip.open(path,'rb') as f:state=pickle.load(f)
    if state['protocol_hash']!=protocol_hash:raise ValueError('Checkpoint protocol changed')
    return state

def default_state(protocol_hash):
    return dict(protocol_hash=protocol_hash,next_index=0,tracker=m.NwcSafRdtTracker(m.CFG,separate_observation_support=True),
                previous_labels=None,previous_objects=[],previous_radar_time=None,active={},next_track=1,paired_processed=0,invalid_frames=0,elapsed_s=0.)

def run(sid,limit=None,smoke=False):
    plan=read(ROOT/'plan.json');seq=next(s for s in plan['sequences'] if s['id']==sid)
    directory=sequence_dir(sid,smoke);directory.mkdir(parents=True,exist_ok=True)
    lock=acquire_file_lock(directory/'worker.lock')
    protocol_hash=sha(ROOT/'protocol.json')
    done=directory/'complete.json'
    if done.exists() and not smoke:return read(done)
    state=restore(directory,protocol_hash) or default_state(protocol_hash)
    g=dict(np.load(source.geometry_path(seq['grid_key'])));mp=mapping(seq['grid_key'],g)
    reader=SnapshotReader(g,seq['grid_key']);db=journal(directory)
    start_index=state['next_index'];times=seq['times_ns'];stop=min(len(times),limit) if limit else len(times)
    with sqlite3.connect(ROOT/'inventory/inventory.sqlite3') as inv:paired={int(t) for t, in inv.execute('select time_ns from paired')}
    if start_index:
        last_time=pd.Timestamp(times[start_index-1]).isoformat()
        db.execute('DELETE FROM frames WHERE idx>=?',(start_index,));db.execute('DELETE FROM objects WHERE time>?',(last_time,));db.execute('DELETE FROM events WHERE end_idx>=?',(start_index,))
        for event in state['active'].values():
            end_idx=int(np.searchsorted(times,pd.Timestamp(event['end']).value))
            db.execute('INSERT OR REPLACE INTO events VALUES(?,?,?,?)',(event['track'],end_idx,int(event['eligible']),json.dumps(event)))
        db.commit()
        if 'last_input_sha256' in state:
            a,_=reader.load(pd.Timestamp(times[start_index-1]).to_pydatetime())
            if hashlib.sha256(a.tobytes()).hexdigest()!=state['last_input_sha256']:raise ValueError('Checkpoint input changed')
    tick=time.monotonic();prior_elapsed=state['elapsed_s'];frame_times=[]
    def status(stage):
        elapsed=prior_elapsed+time.monotonic()-tick
        value=dict(stage=stage,sequence=sid,processed=state['next_index'],total=len(times),paired_processed=state['paired_processed'],invalid_frames=state['invalid_frames'],
                   last_time=pd.Timestamp(times[state['next_index']-1]).isoformat() if state['next_index'] else None,elapsed_s=round(elapsed,2),
                   recent_seconds_per_rss_frame=float(np.mean(frame_times[-24:])) if frame_times else None,source_start=seq['first'],source_end=seq['last'])
        atomic(directory/'progress.json',value);return value
    try:
        for index in range(start_index,stop):
            began=time.monotonic();t=pd.Timestamp(times[index]).to_pydatetime();invalid=None
            if index%24==0 and shutil.disk_usage(ROOT).free<50*1024**3:raise OSError('Less than 50 GiB free; inputs and outputs retained')
            try:a,valid=reader.load(t)
            except ValueError as exc:
                if str(exc)!='Missing or grossly invalid satellite observation':raise
                invalid=str(exc);state['invalid_frames']+=1
                next_id=state['tracker'].next_track_id;state['tracker'].reset();state['tracker'].next_track_id=next_id
                shape=(len(g['y']),len(g['x']));rdt=dict(semantic_label=np.zeros(shape,np.uint8),cell_id_map=np.zeros(shape,np.int32),track_id_map=np.zeros(shape,np.int32),valid_observation=np.zeros(shape,bool),valid_15m_target_mask=np.zeros(shape,bool),quality_mask=np.zeros(shape,np.uint8))
                state.pop('last_input_sha256',None)
            else:
                rdt=state['tracker'].step_frame(a,np.datetime64(t,'ns'),g['area_km2'],lat_deg=g['latitude'],lon_deg=g['longitude'],tropopause_temp_k=m.scene_reference(a))
                state['last_input_sha256']=hashlib.sha256(a.tobytes()).hexdigest()
            row=dict(time=t.isoformat(),invalid_observation=invalid,cells=len(rdt.get('cells',{})))
            if times[index] in paired:
                selected,z,info=radar(t);labels,current=objects(selected,z,rdt,mp)
                dt=(pd.Timestamp(t)-pd.Timestamp(state['previous_radar_time'])).total_seconds()/60 if state['previous_radar_time'] else None
                links=associate(state['previous_labels'],state['previous_objects'],labels,current,dt)
                new_active={}
                for obj in current:
                    cid=obj['component'];tid=links.get(cid)
                    if tid is None:
                        tid=f"s{sid:04d}_e{state['next_track']:07d}";state['next_track']+=1
                        event=dict(track=tid,sequence=sid,start=t.isoformat(),end=t.isoformat(),frames=0,coincidence_run=0,max_coincidence_run=0,strong_run=0,max_strong_run=0,max_radar_km2=0,max_strong_area45_km2=0,max_overlap_fraction=0.,best_intersection_km2=-1,best_time=t.isoformat(),eligible=False)
                    else:event=dict(state['active'][tid])
                    obj.update(track=tid,time=t.isoformat());event.update(end=t.isoformat(),frames=event['frames']+1,complete=False)
                    event['coincidence_run']=event['coincidence_run']+1 if obj['coincidence'] else 0
                    event['strong_run']=event['strong_run']+1 if obj['strong'] else 0
                    event['max_coincidence_run']=max(event['max_coincidence_run'],event['coincidence_run']);event['max_strong_run']=max(event['max_strong_run'],event['strong_run'])
                    event['max_radar_km2']=max(event['max_radar_km2'],obj['radar_km2']);event['max_strong_area45_km2']=max(event['max_strong_area45_km2'],obj['strong_area45_km2'])
                    event['max_overlap_fraction']=max(event['max_overlap_fraction'],obj['overlap_fraction'])
                    if event['coincidence_run']>=2 and obj['intersection_km2']>event['best_intersection_km2']:
                        event.update(best_intersection_km2=obj['intersection_km2'],best_time=t.isoformat(),cy=obj['cy'],cx=obj['cx'],bbox=obj['bbox'])
                    event['eligible']=event['max_coincidence_run']>=2
                    event['area200_duration45_verified']=event['max_strong_run']>=4
                    new_active[tid]=event
                    db.execute('INSERT OR REPLACE INTO objects VALUES(?,?,?)',(t.isoformat(),tid,json.dumps(obj)))
                    db.execute('INSERT OR REPLACE INTO events VALUES(?,?,?,?)',(tid,index,int(event['eligible']),json.dumps(event)))
                for tid,old_event in state['active'].items():
                    if tid not in new_active:
                        old_event=dict(old_event,complete=True)
                        db.execute('INSERT OR REPLACE INTO events VALUES(?,?,?,?)',(tid,index,int(old_event['eligible']),json.dumps(old_event)))
                state.update(previous_labels=labels,previous_objects=current,previous_radar_time=t.isoformat(),active=new_active,paired_processed=state['paired_processed']+1)
                directory.joinpath('frames').mkdir(exist_ok=True)
                target=directory/'frames'/f'{t:%Y%m%dT%H%M}.npz';temp=target.with_suffix('.part.npz')
                np.savez_compressed(temp,semantic_label=rdt['semantic_label'],cell_id=rdt['cell_id_map'],track_id=rdt['track_id_map'],valid=rdt['valid_observation'],valid_history=rdt['valid_15m_target_mask'],quality=rdt['quality_mask'],radar_mask_packed=np.packbits(selected),time=np.array(t.isoformat()),grid_key=np.array(seq['grid_key']))
                temp.replace(target);row.update(radar=info,objects=len(current),coincidences=sum(o['coincidence'] for o in current),frame_file=str(target),frame_sha256=sha(target))
            db.execute('INSERT OR REPLACE INTO frames VALUES(?,?,?,?,?)',(index,t.isoformat(),'invalid_explicit' if invalid else 'processed',int(times[index] in paired),json.dumps(row)));db.commit()
            state['next_index']=index+1;frame_times.append(time.monotonic()-began)
            status('running')
            if state['next_index']%24==0:
                state['elapsed_s']=prior_elapsed+time.monotonic()-tick;save_state(directory,state)
                print(json.dumps(dict(sequence=sid,processed=state['next_index'],total=len(times),paired=state['paired_processed'])),flush=True)
            del rdt
        if not smoke:
            for event in state['active'].values():
                event['complete']=True
                db.execute('INSERT OR REPLACE INTO events VALUES(?,?,?,?)',(event['track'],state['next_index']-1,int(event['eligible']),json.dumps(event)))
            db.commit()
        state['elapsed_s']=prior_elapsed+time.monotonic()-tick;save_state(directory,state)
        result=status('smoke_complete' if smoke else 'complete');atomic(directory/('smoke_complete.json' if smoke else 'complete.json'),result)
        return result
    except Exception as exc:
        status('failed');atomic(directory/'error.json',dict(error=repr(exc),next_index=state['next_index']));raise
    finally:reader.close();db.close();lock.close()

def self_test():
    assert not bool(np.array([.5])>.5) and bool(np.array([np.nextafter(.5,1)])>.5)
    labels=np.zeros((8,8),np.int32);labels[1:4,1:4]=1
    prev=[dict(component=1,cy=2.,cx=2.,track='a')]
    current=[dict(component=1,cy=2.,cx=2.)]
    assert associate(labels,prev,labels,current,15)=={1:'a'}
    assert associate(labels,prev,labels,current,30)=={}
    print('strict threshold and spatial association/cadence checks passed')

def main():
    p=argparse.ArgumentParser();p.add_argument('--sequence',type=int);p.add_argument('--smoke',type=int);p.add_argument('--self-test',action='store_true');args=p.parse_args()
    if args.self_test:self_test();return
    if args.sequence is None:p.error('--sequence is required')
    print(json.dumps(run(args.sequence,limit=args.smoke,smoke=bool(args.smoke))),flush=True)

if __name__=='__main__':main()
