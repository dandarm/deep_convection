"""Audit all 2022 OPERA candidate groups against connected area and persistence."""
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime,timedelta
from functools import lru_cache
import argparse
import csv
import ctypes
import importlib.util
from io import BytesIO
import json
import os
from pathlib import Path
import sqlite3
import sys
import time

import h5py
import numpy as np
from scipy.ndimage import label

BASE=Path(r"E:\Datasets\Deep_convection\processed\opera_event_screen_v2_qi050")
PREVIOUS=Path(r"E:\Datasets\MSG-SEVIRI\_acquisition\opera_candidates_2012_2016")
OUT=BASE/"area_duration_2022"
sys.path.insert(0,str(BASE))
from render_event_review import groups

spec=importlib.util.spec_from_file_location("previous_audit",PREVIOUS/"audit_2012_areas.py")
old=importlib.util.module_from_spec(spec)
spec.loader.exec_module(old)
PROJECT=old.Transformer.from_crs(4326,old.CRS,always_xy=True)

library=Path(r"C:\ProgramData\Anaconda3\Library\bin\libdeflate.dll")
with os.add_dll_directory(str(library.parent)):
    dll=ctypes.CDLL(str(library))
dll.libdeflate_alloc_decompressor.restype=ctypes.c_void_p
dll.libdeflate_free_decompressor.argtypes=[ctypes.c_void_p]
dll.libdeflate_zlib_decompress.argtypes=[ctypes.c_void_p,ctypes.c_char_p,ctypes.c_size_t,
                                        ctypes.c_void_p,ctypes.c_size_t,ctypes.POINTER(ctypes.c_size_t)]
dll.libdeflate_zlib_decompress.restype=ctypes.c_int


@lru_cache(maxsize=512)
def metadata(path):
    with h5py.File(BytesIO(payload(path))) as f:
        if f["dataset1/what"].attrs["quantity"]!=b"DBZH" or f["dataset2/what"].attrs["quantity"]!=b"QIND":
            raise ValueError("Expected ODYSSEY DBZH and QIND")
        d=f["dataset1/data1/data"]
        q=f["dataset2/data1/data"]
        if d.shape!=(2200,1900) or q.shape!=d.shape:
            raise ValueError("Unexpected radar grid")
        return dict(f["dataset1/what"].attrs),dict(f["dataset2/what"].attrs),d.chunks,q.chunks


@lru_cache(maxsize=128)
def payload(path):
    return Path(path).read_bytes()


@lru_cache(maxsize=384)
def chunk(path,name,y,x):
    with h5py.File(BytesIO(payload(path))) as f:
        d=f[name]
        shape=d.chunks
        dtype=d.dtype
        filters=d.id.get_create_plist()
        if filters.get_nfilters()!=1 or filters.get_filter(0)[0]!=1:
            result=d[y:y+shape[0],x:x+shape[1]]
            result.setflags(write=False)
            return result
        mask,compressed=d.id.read_direct_chunk((y,x))
    result=np.empty(shape,dtype=dtype)
    if mask==1:
        result[:]=np.frombuffer(compressed,dtype=dtype).reshape(shape)
    elif mask==0:
        ctx=dll.libdeflate_alloc_decompressor()
        if not ctx:
            raise MemoryError("libdeflate decompressor allocation failed")
        try:
            actual=ctypes.c_size_t()
            error=dll.libdeflate_zlib_decompress(ctx,compressed,len(compressed),result.ctypes.data,
                                                result.nbytes,ctypes.byref(actual))
            if error or actual.value!=result.nbytes:
                raise OSError("Invalid compressed HDF5 chunk")
        finally:
            dll.libdeflate_free_decompressor(ctx)
    else:
        raise ValueError("Unexpected HDF5 filter mask")
    result.setflags(write=False)
    return result


def read_region(path,name,bounds,shape):
    y0,y1,x0,x1=bounds
    output=np.empty((y1-y0,x1-x0),dtype=np.float64)
    dy,dx=shape
    for y in range((y0//dy)*dy,y1,dy):
        for x in range((x0//dx)*dx,x1,dx):
            block=chunk(path,name,y,x)
            a,b=max(y,y0),min(y+block.shape[0],y1)
            c,d=max(x,x0),min(x+block.shape[1],x1)
            output[a-y0:b-y0,c-x0:d-x0]=block[a-y:b-y,c-x:d-x]
    return output


def inspect_frame(stamp,bounds):
    path=old.ROOT/f"{stamp:%Y/%m/%d}/OPERA/COMP/OPERA@{stamp:%Y%m%dT%H%M}@0@DBZH_QIND.h5"
    # File presence for this immutable OPERA year is cached by day.
    if path.name not in files(stamp.date()):
        return dict(state="missing")
    zm,qm,dshape,qshape=metadata(str(path))
    z=read_region(str(path),"dataset1/data1/data",bounds,dshape)
    q=read_region(str(path),"dataset2/data1/data",bounds,qshape)
    valid=np.isfinite(z)&(z!=zm["nodata"])&np.isfinite(q)&(q!=qm["nodata"])
    if "undetect" in qm:
        valid &= q!=qm["undetect"]
    q=q*qm["gain"]+qm["offset"]
    valid &= (q>=.5)&(q<=1)
    z=np.where(valid&(z!=zm["undetect"]),z*zm["gain"]+zm["offset"],-np.inf)
    marks,_=label(z>=45,structure=old.CONNECT)
    counts=np.bincount(marks.ravel())
    objects={}
    for identity in np.unique(marks[z>=50]):
        if identity==0 or counts[identity]*4<16:
            continue
        yy,xx=np.where(marks==identity)
        mask=marks==identity
        objects[int(identity)]=dict(mask=mask,area=int(counts[identity]*4),
            peak=float(z[mask].max()),cx=float(xx.mean()),cy=float(yy.mean()),
            edge=bool(yy.min()==0 or xx.min()==0 or yy.max()==z.shape[0]-1 or xx.max()==z.shape[1]-1))
    return dict(state="observed",labels=marks,objects=objects)


@lru_cache(maxsize=512)
def files(day):
    folder=old.ROOT/f"{day:%Y/%m/%d}/OPERA/COMP"
    return {p.name for p in folder.glob("*@DBZH_QIND.h5")}


def audit(event):
    anchor=datetime.fromisoformat(event["timestamp_utc"])
    x,y=PROJECT.transform(
        float(event["longitude"]),float(event["latitude"]))
    col,row=int(x//2000),int(-y//2000)
    y0,y1=max(0,row-old.RADIUS),min(2200,row+old.RADIUS+1)
    x0,x1=max(0,col-old.RADIUS),min(1900,col+old.RADIUS+1)
    bounds=y0,y1,x0,x1
    centre=inspect_frame(anchor,bounds)
    trace={}
    if centre["state"]=="observed":
        identity=int(centre["labels"][row-y0,col-x0])
        if identity in centre["objects"]:
            trace[0]=centre["objects"][identity]
    if not trace:
        return dict(event_id=event["event_id"],timestamp_utc=event["timestamp_utc"],status="seed_not_found"),[]
    missing=0
    inspected=1
    for direction in (-1,1):
        previous=trace[0]
        for i in range(1,7):
            offset=direction*i*15
            current=inspect_frame(anchor+timedelta(minutes=offset),bounds)
            inspected+=1
            missing+=current["state"]=="missing"
            obj=old.choose(previous,current)
            if obj is None:
                break
            trace[offset]=obj
            previous=obj
    record=dict(event_id=event["event_id"],timestamp_utc=event["timestamp_utc"],status="measured",
        latitude=float(event["latitude"]),longitude=float(event["longitude"]),
        original_tile_area45_km2=float(event["connected_km2"]),
        seed_object_area45_km2=trace[0]["area"],max_object_area45_km2=max(o["area"] for o in trace.values()),
        matched_frames=len(trace),observed_track_span_min=max(trace)-min(trace),
        missing_frames=missing,inspected_frames=inspected,
        censored_left=int(-90 in trace),censored_right=int(90 in trace),
        object_touches_crop_edge=int(any(o["edge"] for o in trace.values())),
        **{f"longest_area{a}_min":old.longest(trace,a) for a in (32,50,100,200)})
    details=[dict(event_id=event["event_id"],timestamp_utc=(anchor+timedelta(minutes=m)).isoformat(),
        offset_min=m,area45_km2=o["area"],peak_dbz=o["peak"],crop_edge=int(o["edge"])) for m,o in sorted(trace.items())]
    return record,details


def event_plan():
    file=OUT/"events.csv"
    if file.exists():
        with file.open(encoding="utf-8",newline="") as f:
            return list(csv.DictReader(f))
    rows=[]
    with (BASE/"radar_candidates.csv").open(encoding="utf-8",newline="") as f:
        for row in csv.DictReader(f):
            if row["timestamp_utc"].startswith("2022-"):
                for name in ("tile_row","tile_col"):
                    row[name]=int(row[name])
                for name in ("longitude","latitude","peak_dbz","growth_dbz","connected_km2",
                             "core_qi_min","core_qi_median","next_neighbor_peak_dbz"):
                    row[name]=float(row[name])
                rows.append(row)
    events=groups(rows)
    for i,e in enumerate(events,1):
        e["event_id"]=f"event_2022_{i:05d}"
        e["video"]=e["event_id"]+"_detail.mp4"
    old.write(file,events)
    return events


def audit_day(events):
    results=[]
    for event in events:
        try:
            record,trace=audit(event)
            results.append((event["event_id"],record,trace,None))
        except Exception as exc:
            results.append((event["event_id"],None,None,str(exc)))
    return results


def verify():
    with (PREVIOUS/"videos_2012/events.csv").open(encoding="utf-8",newline="") as f:
        samples=list(csv.DictReader(f))
    with (PREVIOUS/"area_duration_audit/event_area_duration.csv").open() as f:
        expected={r["event_id"]:r for r in csv.DictReader(f)}
    fields=("seed_object_area45_km2","max_object_area45_km2","matched_frames",
            "observed_track_span_min","longest_area32_min","longest_area50_min",
            "longest_area100_min","longest_area200_min")
    for identity in ("event_2012_0018","event_2012_0022","event_2012_0029"):
        e=next(e for e in samples if e["event_id"]==identity)
        result,_=audit(e)
        for name in fields:
            assert float(result[name])==float(expected[identity][name]),(identity,name,result[name],expected[identity][name])
        print(f"verified {identity}",flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify",action="store_true")
    args=parser.parse_args()
    if args.verify:
        verify()
        return
    OUT.mkdir(parents=True,exist_ok=True)
    events=event_plan()
    db=sqlite3.connect(OUT/"audit.sqlite3")
    db.execute("PRAGMA journal_mode=WAL")
    db.execute("CREATE TABLE IF NOT EXISTS results (event_id TEXT PRIMARY KEY, record TEXT NOT NULL, trace TEXT NOT NULL)")
    db.execute("CREATE TABLE IF NOT EXISTS errors (event_id TEXT PRIMARY KEY, message TEXT NOT NULL)")
    completed={row[0] for row in db.execute("SELECT event_id FROM results")}
    pending=[e for e in events if e["event_id"] not in completed]
    started=time.monotonic()
    processed=len(completed)
    failures=0
    def update():
        saved=[json.loads(r[0]) for r in db.execute("SELECT record FROM results")]
        accepted=sum(r.get("longest_area100_min",-1)>=45 for r in saved)
        state=dict(status="running",completed=processed,total=len(events),accepted_100km2_45min=accepted,
                   errors=failures,elapsed_seconds=round(time.monotonic()-started,1),
                   updated_local=datetime.now().isoformat())
        stage=(OUT/"progress.json").with_suffix(".tmp")
        stage.write_text(json.dumps(state,indent=2),encoding="utf-8")
        stage.replace(OUT/"progress.json")
        print(json.dumps(state),flush=True)
    pending_days=defaultdict(list)
    for event in pending:
        pending_days[event["timestamp_utc"][:10]].append(event)
    next_report=processed+100
    with ProcessPoolExecutor(max_workers=3) as pool:
        jobs={pool.submit(audit_day,group):day for day,group in pending_days.items()}
        for task in as_completed(jobs):
            results=task.result()
            with db:
                for identifier,record,trace,error in results:
                    if error is not None:
                        failures+=1
                        db.execute("INSERT OR REPLACE INTO errors VALUES (?,?)",(identifier,error))
                        print(f"error {identifier} {error}",flush=True)
                    else:
                        db.execute("INSERT OR REPLACE INTO results VALUES (?,?,?)",
                                   (identifier,json.dumps(record),json.dumps(trace)))
                        db.execute("DELETE FROM errors WHERE event_id=?",(identifier,))
                        processed+=1
            if processed+failures>=next_report:
                update()
                next_report=processed+failures+100
    records=[json.loads(row[0]) for row in db.execute("SELECT record FROM results ORDER BY event_id")]
    details=[t for row in db.execute("SELECT trace FROM results ORDER BY event_id") for t in json.loads(row[0])]
    old.write(OUT/"event_area_duration.csv",records)
    old.write(OUT/"event_traces.csv",details)
    comparison=[]
    for area in (32,50,100,200):
        for duration in (15,30,45,60):
            kept=[r for r in records if r.get(f"longest_area{area}_min",-1)>=duration]
            comparison.append(dict(min_area45_km2=area,min_duration_min=duration,retained_groups=len(kept)))
    old.write(OUT/"threshold_comparison.csv",comparison)
    selected=[r for r in records if r.get("longest_area100_min",-1)>=45]
    lookup={e["event_id"]:e for e in events}
    merged=[dict(lookup[r["event_id"]],**{k:v for k,v in r.items() if k not in lookup[r["event_id"]]}) for r in selected]
    old.write(OUT/"selected_events_100km2_45min.csv",merged)
    update()
    state=json.loads((OUT/"progress.json").read_text())
    state["status"]="completed" if not failures else "completed_with_errors"
    (OUT/"progress.json").write_text(json.dumps(state,indent=2),encoding="utf-8")
    print(json.dumps(dict(final=state,comparison=comparison)),flush=True)


if __name__=="__main__":
    main()

