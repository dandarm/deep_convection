from collections import defaultdict
import csv
from datetime import datetime, timedelta
from functools import lru_cache
from io import BytesIO
import os
from pathlib import Path
import shutil
import sqlite3
import subprocess

import h5py
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from pyproj import Transformer
from shapefile import Reader
import xarray as xr

BASE = Path(r"E:\Datasets\Deep_convection")
RUN = BASE / "processed" / "opera_event_screen_v2_qi050"
ARCHIVE = BASE / "raw"
SAT = BASE / "processed" / "msg_seviri" / "rss_7ch_bt_emma_30N70N"
LAEA = "+proj=laea +lat_0=55 +lon_0=10 +x_0=1950000 +y_0=-2100000 +datum=WGS84 +units=m"
GEOS = "+proj=geos +lon_0=9.5 +h=35785831 +a=6378169 +rf=295.488065897014 +units=m"
N = 240
ZOOM = 2
EDGE = 18
MAP = N * ZOOM
HEADER = 112
WIDTH = MAP + 2 * EDGE
HEIGHT = MAP + HEADER + 102
TIMES = range(-45, 46, 15)
FONT = Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts"
TITLE = ImageFont.truetype(str(FONT / "arialbd.ttf"), 25)
NORMAL = ImageFont.truetype(str(FONT / "arial.ttf"), 17)
SMALL = ImageFont.truetype(str(FONT / "arial.ttf"), 14)
NEAREST = Image.Resampling.NEAREST
FFMPEG = shutil.which("ffmpeg")
if not FFMPEG:
    raise RuntimeError("ffmpeg is missing")
RADAR_COLORS = [(35,90,133),(36,162,174),(59,196,116),(236,220,59),(244,130,40),(225,61,54),(247,110,221)]
IR_RADAR_COLORS = [(0,92,52),(20,135,62),(49,174,62),(124,200,58),(197,218,48),(250,232,37),(255,253,145)]


def palette(colors):
    return np.array([np.interp(np.arange(256), np.linspace(0,255,len(colors)), ch)
                     for ch in zip(*colors)]).T.astype(np.uint8)


def indices(values, lo, hi):
    return (np.clip((values - lo) / (hi - lo), 0, 1) * 255).astype(np.uint8)


def groups(rows):
    parents = list(range(len(rows)))
    neighbors = defaultdict(list)

    def root(i):
        while parents[i] != i:
            parents[i] = parents[parents[i]]
            i = parents[i]
        return i

    for i, r in enumerate(rows):
        t = (datetime.fromisoformat(r["timestamp_utc"]) - datetime(1970,1,1)) // timedelta(minutes=15)
        y, x = r["tile_row"], r["tile_col"]
        for dt in (0,1,2):
            for dy in range(-2,3):
                for dx in range(-2,3):
                    if dy*dy + dx*dx > 4:
                        continue
                    for j in neighbors[r["era"], t-dt, y+dy, x+dx]:
                        parents[root(i)] = root(j)
        neighbors[r["era"], t, y, x].append(i)
    merged = defaultdict(list)
    for i,r in enumerate(rows):
        merged[root(i)].append(r)
    events = []
    for members in merged.values():
        best = max(members, key=lambda r: (r["connected_km2"],r["peak_dbz"],r["growth_dbz"]))
        events.append(dict(best, group_candidates=len(members),
                           group_start=members[0]["timestamp_utc"],
                           group_end=members[-1]["timestamp_utc"]))
    events.sort(key=lambda r:(r["timestamp_utc"],r["era"],r["tile_row"],r["tile_col"]))
    for i,e in enumerate(events,1):
        e["event_id"] = f"event_{i:04d}"
        e["video"] = f'{e["event_id"]}_{e["timestamp_utc"].replace(":","").replace("-","")}_{e["era"]}.mp4'
    return events


def make_geography():
    """Coasts and borders on the common 1 km projected grid."""
    coast = Image.new("L",(3800,4400))
    borders = Image.new("L",coast.size)
    transformer = Transformer.from_crs(4326, LAEA, always_xy=True)
    data = Path.home() / ".local/share/cartopy/shapefiles/natural_earth"
    layers = [
        (data / "physical/ne_50m_coastline.shp", coast),
        (data / "cultural/ne_50m_admin_0_boundary_lines_land.shp", borders),
    ]
    for path,target in layers:
        if not path.exists():
            print(f"Geography unavailable: {path}",flush=True)
            continue
        draw = ImageDraw.Draw(target)
        with Reader(str(path)) as shapes:
            for shape in shapes.iterShapes():
                coords = np.asarray(shape.points)
                if not len(coords):
                    continue
                x,y = transformer.transform(coords[:,0],coords[:,1])
                xy = np.column_stack((x/1000,-y/1000))
                ends = [*shape.parts,len(coords)]
                for i,j in zip(ends,ends[1:]):
                    if j-i>1 and np.isfinite(xy[i:j]).all():
                        draw.line([tuple(p) for p in xy[i:j]],fill=255,width=1)
    return coast,borders


def radar_path(era,t):
    recent = era=="cirrus"
    product = "DBZH" if recent else "DBZH_QIND"
    archive = "opera_cirrus_15min" if recent else "opera"
    return ARCHIVE / archive / f"{t:%Y/%m/%d}/OPERA/COMP/OPERA@{t:%Y%m%dT%H%M}@0@{product}.h5"


def radar_crop(era,t,x,y):
    recent = era=="cirrus"
    path=radar_path(era,t)
    if not path.exists():
        return None
    f=1 if recent else 2
    region=np.s_[y//f:(y+N)//f, x//f:(x+N)//f]
    with h5py.File(path,"r") as h:
        d=h["dataset1/data1"]
        dm=(d if recent else h["dataset1"])["what"].attrs
        q=d["quality1"] if recent else h["dataset2"]
        qm=q["what"].attrs
        if dm["quantity"] != b"DBZH":
            raise ValueError(f"Unknown reflectivity data in {path}")
        if recent and q["how"].attrs["task"] != b"pl.imgw.quality.qi_total":
            raise ValueError(f"Unknown quality index in {path}")
        if not recent and qm["quantity"] != b"QIND":
            raise ValueError(f"Unknown quality index in {path}")
        z=d["data"][region]
        quality=q["data" if recent else "data1/data"][region]
        usable=np.isfinite(quality)&(quality!=qm["nodata"])
        if "undetect" in qm:
            usable &= quality!=qm["undetect"]
        quality=quality*qm["gain"]+qm["offset"]
        usable &= (quality>=.5)&(quality<=1)&(z!=dm["nodata"])&np.isfinite(z)
        observed_no_echo=(z==dm["undetect"])&usable
        val=np.where(usable&~observed_no_echo,z*dm["gain"]+dm["offset"],np.nan)
    if f>1:
        return tuple(np.repeat(np.repeat(a,f,axis=0),f,axis=1) for a in (val,usable))
    return val,usable


@lru_cache(maxsize=4)
def sat_day(day):
    path=SAT / f"{day:%Y}" / f"{day:%Y%m%d}.zarr"
    if not path.exists():
        return None
    ds=xr.open_zarr(path,chunks=None,consolidated=True)
    times={np.datetime64(t,"ns"):i for i,t in enumerate(ds.time.values)}
    channels=list(map(str,ds.channel.values))
    return ds,times,channels.index("IR_108")


def nearest_axis(axis, values):
    forward=axis[0]<axis[-1]
    coords=axis if forward else axis[::-1]
    k=np.searchsorted(coords,values).clip(1,len(coords)-1)
    k-=np.abs(values-coords[k-1])<np.abs(values-coords[k])
    return k if forward else len(coords)-1-k


def satellite_crop(t, px,py):
    found=sat_day(t.date())
    if found is None:
        return None
    ds,times,channel=found
    idx=times.get(np.datetime64(t,"ns"))
    if idx is None:
        return None
    xs,ys=ds.x.values,ds.y.values
    good=(np.isfinite(px)&np.isfinite(py)&(px>=xs.min())&(px<=xs.max())&
          (py>=ys.min())&(py<=ys.max()))
    if not good.any():
        return None
    row=nearest_axis(ys,py[good])
    col=nearest_axis(xs,px[good])
    r0,r1=int(row.min()),int(row.max())+1
    c0,c1=int(col.min()),int(col.max())+1
    tile=ds.seviri.isel(time=idx,channel=channel,y=slice(r0,r1),x=slice(c0,c1)).transpose("y","x")
    result=np.full(px.shape,np.nan,dtype=np.float32)
    result[good]=np.asarray(tile)[row-r0,col-c0]
    return result


def frame_image(e,t,anchor,crop,coast,borders,sat_xy,combined):
    east,north=crop
    radar=radar_crop(e["era"],t,east,north)
    bt=satellite_crop(t,*sat_xy) if combined else None
    image=Image.new("RGB",(WIDTH*(2 if combined else 1),HEIGHT),(16,24,37))
    draw=ImageDraw.Draw(image)
    draw.text((EDGE,9),f'{e["event_id"]}  |  {e["era"].upper()}  |  {t:%Y-%m-%d %H:%M} UTC',font=TITLE,fill="white")
    draw.text((EDGE,42),f'Centro {anchor:%d %b %H:%M} UTC   |   {e["latitude"]:.2f} N, {e["longitude"]:+.2f} E',font=NORMAL,fill="#d3deed")
    draw.text((EDGE,66),f'Picco {e["peak_dbz"]:.1f} dBZ   |   incremento {e["growth_dbz"]:.1f} dBZ / 15 min   |   nucleo {e["connected_km2"]:.0f} km2',font=SMALL,fill="#d3deed")
    for panel in range(2 if combined else 1):
        left=panel*WIDTH+EDGE
        if panel and bt is not None:
            vals=indices(np.nan_to_num(bt,nan=295),205,295)
            background=np.stack((vals//2+18,vals//2+32,vals//2+66),axis=2).astype(np.uint8)
        else:
            background=np.full((N,N,3),(39,48,62),dtype=np.uint8)
        colors=palette(IR_RADAR_COLORS if panel else RADAR_COLORS)
        if radar is not None:
            z,quality=radar
            if not panel:
                background[quality]=(12,25,40)
            echo=np.isfinite(z)&(z>=5)
            background[echo]=colors[indices(z[echo],5,65)]
        img=Image.fromarray(background).resize((MAP,MAP),NEAREST)
        img.paste((100,119,137),(0,0),borders)
        img.paste((171,189,203),(0,0),coast)
        image.paste(img,(left,HEADER))
        draw.text((left,90),"OPERA DBZH | QI >= 0.50" if not panel else
                  ("SEVIRI IR 10.8 + OPERA" if bt is not None else "SEVIRI non disponibile per questo orario"),font=SMALL,fill="white")
        if radar is None:
            draw.text((left+32,HEADER+25),"Frame radar assente",font=NORMAL,fill="white")
        mark_x=left+int((e["tile_col"]*20+10-east)*ZOOM)
        mark_y=HEADER+int((e["tile_row"]*20+10-north)*ZOOM)
        draw.rectangle((mark_x-20,mark_y-20,mark_x+20,mark_y+20),outline="white",width=1)
        bar=np.tile(colors[np.linspace(0,255,MAP,dtype=int)][None,:,:],(12,1,1))
        image.paste(Image.fromarray(bar),(left,HEADER+MAP+12))
        for dbz in (5,20,35,50,65):
            bx=left+int((dbz-5)/60*(MAP-16))
            draw.text((bx,HEADER+MAP+28),str(dbz),font=SMALL,fill="white")
        draw.text((left,HEADER+MAP+54),"dBZ   |   Quadro 240 x 240 km   |   Passo 15 min",font=SMALL,fill="#d3deed")
        draw.text((left,HEADER+MAP+76),"Il riquadro bianco indica la tessera del candidato.",font=SMALL,fill="#d3deed")
    return image,radar is not None,bt is not None


def render(e,out,geography,preview=False):
    anchor=datetime.fromisoformat(e["timestamp_utc"])
    east=int(np.clip(e["tile_col"]*20+10-N//2,0,3800-N))
    north=int(np.clip(e["tile_row"]*20+10-N//2,0,4400-N))
    bbox=(east,north,east+N,north+N)
    coast,borders=(layer.crop(bbox).resize((MAP,MAP),NEAREST) for layer in geography)
    stamps=[anchor+timedelta(minutes=k) for k in TIMES]
    combined=any((SAT/f"{t:%Y}"/f"{t:%Y%m%d}.zarr").is_dir() for t in stamps)
    sat_xy=None
    if combined:
        x,y=np.meshgrid((east+np.arange(N)+.5)*1000,-(north+np.arange(N)+.5)*1000)
        sat_xy=Transformer.from_crs(LAEA,GEOS,always_xy=True).transform(x,y)
    final=out / e["video"]
    temp=final.with_suffix(".part")
    output=BytesIO()
    have_radar=have_sat=0
    for t in stamps:
        image,has_radar,has_sat=frame_image(e,t,anchor,(east,north),coast,borders,sat_xy,combined)
        output.write(image.tobytes())
        have_radar+=has_radar
        have_sat+=has_sat
        if preview and t==anchor:
            image.save(final.with_suffix(".png"))
    size=f"{WIDTH*(2 if combined else 1)}x{HEIGHT}"
    command=[FFMPEG,"-nostdin","-hide_banner","-loglevel","error","-f","rawvideo",
             "-pix_fmt","rgb24","-s",size,"-r","2","-i","pipe:0","-c:v","libx264",
             "-threads","1","-preset","ultrafast","-crf","20","-pix_fmt","yuv420p",
             "-movflags","+faststart","-y","-f","mp4",str(temp)]
    job=subprocess.run(command,input=output.getvalue(),capture_output=True,
                       creationflags=subprocess.CREATE_NO_WINDOW)
    if job.returncode:
        raise RuntimeError(job.stderr.decode(errors="replace"))
    temp.replace(final)
    return have_radar,have_sat


def main():
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    out=args.output
    out.mkdir(parents=True,exist_ok=True)
    manifest=out/"events.csv"
    if manifest.exists():
        with manifest.open(newline="",encoding="utf-8") as source:
            events=list(csv.DictReader(source))
        for row in events:
            row.update({k:int(row[k]) for k in ("tile_row","tile_col","group_candidates")})
            row.update({k:float(row[k]) for k in ("latitude","longitude","peak_dbz","growth_dbz","connected_km2")})
    else:
        db=RUN/"screening.sqlite3"
        with sqlite3.connect(db.as_uri()+"?mode=ro",uri=True) as conn:
            conn.row_factory=sqlite3.Row
            rows=[dict(row) for row in conn.execute(
                "SELECT * FROM candidates ORDER BY timestamp_utc,era,tile_row,tile_col,peak_dbz")]
        events=groups(rows)
        if not events:
            raise RuntimeError("No candidates in snapshot")
        staging=manifest.with_suffix(".tmp")
        with staging.open("w",newline="",encoding="utf-8") as sink:
            writer=csv.DictWriter(sink,fieldnames=list(events[0]))
            writer.writeheader()
            writer.writerows(events)
        staging.replace(manifest)
        print(f"snapshot candidates={len(rows)} events={len(events)}",flush=True)
    geography=make_geography()
    # Show a satellite-backed 2020 case and recent CIRRUS cases first.
    def priority(e):
        if e["era"]=="odyssey":
            return (0,-e["connected_km2"])
        if e["timestamp_utc"].startswith("2026-08-29"):
            return (1,-e["connected_km2"])
        return (2,-e["connected_km2"])
    done=0
    errors=0
    for e in sorted(events,key=priority):
        if (out/e["video"]).is_file():
            done+=1
            continue
        try:
            radar,satellite=render(e,out,geography,preview=done in (0,1,10))
        except (OSError,ValueError,KeyError,RuntimeError) as exc:
            errors+=1
            print(f"error {e['event_id']} {exc}",flush=True)
            continue
        done+=1
        if done<=15 or done%25==0 or done==len(events):
            print(f"done={done}/{len(events)} {e['video']} radar={radar}/7 seviri={satellite}/7 errors={errors}",flush=True)
    print(f"final done={done}/{len(events)} errors={errors}",flush=True)
    return int(bool(errors))


if __name__=="__main__":
    raise SystemExit(main())

