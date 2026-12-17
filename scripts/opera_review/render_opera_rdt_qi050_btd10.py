"""Ten isolated video trials: original RDT source plus OPERA 50/40 envelope.

RDT_original is imported read-only, using its SEVIRI-only GEN configuration.
No proxy teacher, neural prediction, radar calibration or interpolated time slots.
"""
import os
for _key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ.setdefault(_key,'1')
import argparse
import ast
from concurrent.futures import ProcessPoolExecutor,as_completed
from dataclasses import asdict
from datetime import datetime,timedelta,timezone
import hashlib
import html
import json
import multiprocessing
from pathlib import Path
import shutil
import subprocess
import sys
import time

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.cm import ScalarMappable
from matplotlib.colors import BoundaryNorm,ListedColormap,to_rgb,Normalize
from matplotlib.patches import Patch,Rectangle
import numpy as np
import pandas as pd
from PIL import Image
from pyproj import CRS,Transformer
from scipy.ndimage import binary_dilation,binary_closing,binary_propagation,gaussian_filter
import xarray as xr

BASE=Path(__file__).resolve().parent
REPO=Path(r'C:\Users\Daniele.LOKI\Documents\Progetti\deep_convection')
sys.path[:0]=[str(BASE),str(REPO/'src'),str(REPO/'RDT_original')]
from rdt_nwcsaf.config import NwcSafRdtConfig,SEVIRI_7CH_NAMES
from rdt_nwcsaf.pipeline import NwcSafRdtTracker
from emma_gpm.rdt_teacher import projected_pixel_areas
import render_event_full_domain as old
import prototype_opera_soft_mask as masks
import audit_2022_area_duration as radar_io
from cached_review_canvas import CachedReviewWriter

CACHE_OUT=BASE/'area_duration_2022/videos_rdt_original_core50_support40_trial10_20261126'
OUT=BASE/'area_duration_2022/videos_rdt_original_core50_support40_trial10_qi050_btd10_v6_20261211'
SEVIRI=Path(r'E:\Datasets\MSG-SEVIRI')
QI_MIN=.5
# Display clipping only: the Kelvin arrays and BTD values are unchanged.
old.BTD_SCALE=Normalize(vmin=-10.,vmax=10.,clip=True)
old.BTD_TICKS=[-10,-5,0,5,10]
CFG=NwcSafRdtConfig(enforce_stretched_mask=False,nwp_conv_filter=False,discri_scheme='GEN')
CORE_KW=dict(low_dbz=40.,seed_dbz=50.,closing_km=4.,edge_sigma_km=4.,cell_km=2.)
CROP=96
WARMUP=90
RADAR_ALPHA=.85
RDT_ALPHA=.45
TOP_RDT_ALPHA=.62
RDT_LEFT_ALPHA=0.
RENDERER=REPO/'scripts/build_extended_test_videos.py'
_tree=ast.parse(RENDERER.read_text(encoding='utf-8'))
RDT_PALETTE=next(ast.literal_eval(n.value)['rdt'] for n in _tree.body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='PALETTE' for t in n.targets))
NATIVE_TO_FIVE=np.array([0,1,2,2,3,3,4],dtype=np.uint8)
RDT_COLORS=np.array([to_rgb(c) for c in RDT_PALETTE],np.float32)
RDT_NAMES=['Sfondo (trasparente)','Nube fredda non convettiva','Sviluppo','Maturità / decadimento','Overshooting top']


def atomic(path,data):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_name(path.name+f'.{os.getpid()}.{time.time_ns()}.part');temp.write_text(json.dumps(data,indent=2,ensure_ascii=False),encoding='utf-8');temp.replace(path)


def digest(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def scientific_protocol():
    sources={str(p.relative_to(REPO)):digest(p) for p in sorted((REPO/'RDT_original/rdt_nwcsaf').glob('*.py'))}
    return dict(rdt_source='RDT_original/rdt_nwcsaf.pipeline.NwcSafRdtTracker',
        rdt_source_sha256=sources,rdt_config=asdict(CFG),
        rdt_kwargs=dict(calibrated_model=None,use_ancillary_ct=False,use_hrw_amv=False,use_parallax_correction=False,separate_observation_support=True),
        radiometric_reference='Causal per-frame scene reference, same 0.6 WV062 P10 + 0.4 IR108 P05 estimator as RDT_original/scripts/analyze_pure_and_opera_truth.py; IR108<235 K selector, >=50 samples, otherwise WV062 P05; clipped 205..226 K. Not WMO tropopause.',
        rdt_classes_shown=[0,1,2,3,4,5,6],rdt_native_to_five=NATIVE_TO_FIVE.tolist(),rdt_palette=RDT_PALETTE,rdt_palette_source=str(RENDERER),rdt_palette_source_sha256=digest(RENDERER),rdt_background_transparent=True,rdt_alpha=RDT_ALPHA,rdt_left_alpha=RDT_LEFT_ALPHA,rdt_top_alpha=TOP_RDT_ALPHA,radar_top_alpha=1.,left_panel="BTD only, no RDT or radar",centre_panel="IR108 gray_r 205..295 K plus EUMETNET radar",blend_mode="normal alpha",rdt_full_domain_before_crop=True,rdt_cadence_min=5,warmup_minutes=WARMUP,
        radar_core=CORE_KW,radar_full_domain_before_crop=True,radar_qi_threshold=QI_MIN,radar_qi_comparison=">=",radar_qi_gate_in_seeds_support_propagation_and_display=True,radar_coverage_denominator="physical observation coverage, unchanged; rejected QI centres remain unknown",btd_display_limits_k=[-10,10],btd_display_clipped=True,
        radar_gross_validity_dbz=[-100,95],radar_cadence_min=15,
        radar_soft_source_sha256=digest(BASE/'prototype_opera_soft_mask.py'),
        output_time_interpolation=False,scientific_use='visual diagnostic, not validated operational RDT-CW or convection truth')


def oriented(ds):
    x=np.asarray(ds.x.values,float);y=np.asarray(ds.y.values,float)
    old.check_grid(x);old.check_grid(y)
    if tuple(str(v) for v in ds.channel.values)!=tuple(SEVIRI_7CH_NAMES):raise ValueError('Noncanonical channel order')
    return (x if x[0]<x[-1] else x[::-1],y if y[0]>y[-1] else y[::-1])


def geometry():
    path=CACHE_OUT/'geometry.npz'
    if path.exists():return dict(np.load(path))
    with xr.open_zarr(SEVIRI/'2022/20220701.zarr',consolidated=False,chunks=None) as ds:
        x,y=oriented(ds);projection=str(ds.attrs['projection_wkt'])
    tick=time.monotonic();print('geometry: physical ellipsoidal pixel areas',flush=True)
    area=projected_pixel_areas(x,y,projection,allow_invalid=True).astype(np.float32)
    xx,yy=np.meshgrid(x,y);lon,lat=Transformer.from_crs(CRS.from_user_input(projection),4326,always_xy=True).transform(xx,yy)
    np.savez_compressed(path,x=x,y=y,area_km2=area,latitude=lat.astype(np.float32),longitude=lon.astype(np.float32),projection_wkt=np.array(projection))
    print(f'geometry ready in {time.monotonic()-tick:.1f}s; shape={area.shape}',flush=True)
    return dict(np.load(path))


class Frames:
    def __init__(self,g):self.g=g;self.stores={};self.lookup={}
    def store(self,t):
        day=f'{t:%Y%m%d}'
        if day not in self.stores:
            path=SEVIRI/f'{t:%Y}/{day}.zarr'
            ds=xr.open_zarr(path,consolidated=False,chunks=None);x,y=oriented(ds)
            if not np.array_equal(x,self.g['x']) or not np.array_equal(y,self.g['y']):raise ValueError('Changed native geometry')
            if CRS.from_user_input(ds.attrs['projection_wkt'])!=CRS.from_user_input(str(self.g['projection_wkt'])):raise ValueError('Changed projection')
            times=pd.DatetimeIndex(ds.time.values)
            if times.hasnans or times.has_duplicates:raise ValueError('Invalid timestamps')
            self.lookup[day]={pd.Timestamp(v):i for i,v in enumerate(times)};self.stores[day]=ds
        return self.stores[day],self.lookup[day]
    def has(self,t):
        _,indices=self.store(t);return pd.Timestamp(t) in indices
    def load(self,t):
        ds,indices=self.store(t)
        if pd.Timestamp(t) not in indices:raise ValueError(f'Missing SEVIRI {t}')
        a=np.asarray(ds.seviri.isel(time=indices[pd.Timestamp(t)]).transpose('channel','y','x').values,np.float32)
        if ds.y.values[0]<ds.y.values[-1]:a=a[:,::-1,:]
        if ds.x.values[0]>ds.x.values[-1]:a=a[:,:,::-1]
        a=np.ascontiguousarray(a)
        valid=np.isfinite(a).all(0)&(a>=100).all(0)&(a<=400).all(0)&np.isfinite(self.g['area_km2'])
        a[:,~valid]=np.nan
        return a,valid
    def close(self):
        for ds in self.stores.values():ds.close()


def scene_reference(a):
    cold=np.isfinite(a[4])&(a[4]<235.)
    value=.6*np.nanpercentile(a[0][cold],10)+.4*np.nanpercentile(a[4][cold],5) if cold.sum()>=50 else np.nanpercentile(a[0],5)
    return float(np.clip(value,205,226))


def timeline(event):
    return list(pd.date_range(event['video_start'],event['video_end'],freq='15min').to_pydatetime())


def prepare():
    OUT.mkdir(parents=True,exist_ok=True)
    proto=scientific_protocol();cache_proto=json.loads((CACHE_OUT/'rdt_protocol.json').read_text(encoding='utf-8'))
    for key in ('rdt_source_sha256','rdt_config','rdt_kwargs','radiometric_reference','radar_core','radar_soft_source_sha256'):
        if proto[key]!=cache_proto[key]:raise ValueError('Cached scientific provenance changed: '+key)
    previous=OUT/'rdt_protocol.json'
    if previous.exists() and json.loads(previous.read_text(encoding='utf-8'))!=proto:raise ValueError('RDT scientific protocol changed')
    atomic(previous,proto)
    selection=json.loads((BASE/'area_duration_2022/diagnostica_radar_nubi/qi010_qi015_10examples/selected_examples.json').read_text(encoding='utf-8'))['events']
    g=geometry();frames=Frames(g);plan=[]
    try:
        for e in selection:
            slots=timeline(e)
            if not slots:raise ValueError('Empty video')
            context=list(pd.date_range(slots[0]-timedelta(minutes=WARMUP),slots[-1],freq='5min').to_pydatetime())
            for t in context:
                if not frames.has(t):raise ValueError(f'Incomplete RDT context {e["event_id"]} {t}')
            for t in slots:
                if not old.radar_path('odyssey',t).is_file():raise ValueError(f'Missing radar {t}')
            plan.append(dict(e,rdt_start=context[0].isoformat(),rdt_frames=len(context),video_frames=len(slots),output=str(OUT/(e['event_id']+'_rdt_original_core50_support40.mp4'))))
    finally:frames.close()
    atomic(OUT/'plan.json',dict(events=plan,count=len(plan),window_origin='Existing 2022 zone20 video windows; no new event selection',crop_native_seviri_pixels=CROP,output_fps=2,radar_alpha=RADAR_ALPHA))
    return plan,g


def labels_for_event(event,g,limit=None):
    directory=CACHE_OUT/'rdt'/event['event_id']
    if not (directory/'complete.json').exists():raise ValueError('Missing completed original RDT cache')
    if (directory/'complete.json').exists() and limit is None:return json.loads((directory/'complete.json').read_text())
    tracker=NwcSafRdtTracker(CFG,separate_observation_support=True)
    if Path(sys.modules[NwcSafRdtTracker.__module__].__file__).resolve().parent!=(REPO/'RDT_original/rdt_nwcsaf').resolve():raise RuntimeError('Wrong RDT module')
    frames=Frames(g);slots=set(timeline(event));alltimes=list(pd.date_range(event['rdt_start'],event['video_end'],freq='5min').to_pydatetime())
    if limit:alltimes=alltimes[:limit]
    counts=[];tick=time.monotonic()
    try:
        for i,t in enumerate(alltimes):
            began=time.monotonic();a,valid=frames.load(t);reference=scene_reference(a)
            result=tracker.step_frame(a,np.datetime64(t,'ns'),g['area_km2'],lat_deg=g['latitude'],lon_deg=g['longitude'],tropopause_temp_k=reference)
            labels=result['semantic_label'];known=result['valid_observation']
            if np.any(labels[known]>6):raise ValueError('Unexpected RDT labels')
            row=dict(time=t.isoformat(),compute_s=round(time.monotonic()-began,3),cells=len(result['cells']),convective_pixels=int(np.sum(known&(labels>=2)&(labels<=6))),reference_k=reference)
            counts.append(row)
            if t in slots:
                target=directory/f'{t:%Y%m%dT%H%M}.npz';tmp=target.with_suffix('.part.npz')
                np.savez_compressed(tmp,semantic_label=labels,cell_id=result['cell_id_map'],valid=known,valid_history=result['valid_15m_target_mask'],time=np.array(t.isoformat()))
                tmp.replace(target)
            atomic(directory/'progress.json',dict(event_id=event['event_id'],stage='rdt_original',completed=i+1,total=event['rdt_frames'],last=row,elapsed_s=round(time.monotonic()-tick,2)))
            if limit or i%10==0:print(json.dumps(dict(event_id=event['event_id'],stage='rdt_original',frame=i+1,total=event['rdt_frames'],seconds=row['compute_s'])),flush=True)
            del result,a
    finally:frames.close()
    report=dict(event_id=event['event_id'],frames_processed=len(counts),video_frames=event['video_frames'],wall_s=round(time.monotonic()-tick,2),frame_metrics=counts,complete=limit is None,source='RDT_original')
    atomic(directory/('complete.json' if limit is None else 'benchmark.json'),report)
    return report


def eumetnet_palette():
    path=CACHE_OUT/'references/eumetnet_palette_reference.png'
    a=np.asarray(Image.open(path).convert('RGBA'))[...,:3]
    # Exact solid legend swatches from the referenced FMI-hosted animation.
    rgb=[a[y,855].tolist() for y in (325,295,265,235,205,175,145,115,85,55,25)]
    levels=[-6,0,8,12,18,24,30,34,40,45,50,95]
    palette_meta=OUT/'references/palette.json'
    if not palette_meta.exists():atomic(palette_meta,dict(bounds_dbz=levels,colors_rgb=rgb,source_sha256=digest(path),sampling='x=855, y=325,295,...,25; ascending dBZ swatches; >=50 uses top swatch'))
    cmap=ListedColormap(np.array(rgb)/255.,name='eumetnet_animation');cmap.set_bad((0,0,0,0))
    return cmap,BoundaryNorm(levels,len(rgb),clip=True)


def strict_qi_envelope(z,observed,qgood):
    # Same 50/40 hysteresis, 4 km closing and Gaussian edge as the prior prototype.
    # Only trusted observations can seed/support/bridge a selected region.
    trusted=observed&qgood&np.isfinite(z)
    support=trusted&(z>=CORE_KW['low_dbz']);seeds=trusted&(z>=CORE_KW['seed_dbz'])
    cell=CORE_KW['cell_km'];radius=CORE_KW['closing_km']
    n=int(np.ceil(radius/cell));yy,xx=np.mgrid[-n:n+1,-n:n+1]
    disk=(xx*cell)**2+(yy*cell)**2<=radius**2
    closed=(binary_closing(support,structure=disk)|support)&trusted
    region=binary_propagation(seeds,mask=closed) if seeds.any() else np.zeros(support.shape,bool)
    def filt(a):return gaussian_filter(a.astype(float),sigma=CORE_KW['edge_sigma_km']/cell,truncate=4,mode='constant',cval=0)
    coverage=filt(observed)
    score=np.divide(filt(region),coverage,out=np.zeros(z.shape,float),where=coverage>0)
    usable=trusted&(coverage>=.95-1e-12)
    score=np.where(usable,np.clip(score,0,1),np.nan)
    assert not np.any(region&~trusted)
    assert np.isnan(score[~qgood]).all()
    return score


def radar_layers(t,mappings):
    path=old.radar_path('odyssey',t);zm,qm,zchunk,qchunk=radar_io.metadata(str(path))
    bounds=(0,2200,0,1900)
    raw=radar_io.read_region(str(path),'dataset1/data1/data',bounds,zchunk)
    rawq=radar_io.read_region(str(path),'dataset2/data1/data',bounds,qchunk)
    known=np.isfinite(raw)&(raw!=zm['nodata']);und=known&(raw==zm['undetect'])
    z=raw*zm['gain']+zm['offset'];known &= und|(np.isfinite(z)&(z>=-100)&(z<=95))
    qi=rawq*qm['gain']+qm['offset']
    qvalid=np.isfinite(rawq)&np.isfinite(qi)&(qi>=0)&(qi<=1)
    for key in ('nodata','undetect'):
        if key in qm:qvalid &= rawq!=qm[key]
    qgood=qvalid&(qi>=QI_MIN-1e-8)
    score=strict_qi_envelope(np.where(und,-100.,z),known,qgood)
    echo=known&~und&(z>=5)&qgood
    result=[]
    for inside,rr,cc in mappings:
        rz=np.full(inside.shape,np.nan,np.float32);rs=np.zeros(inside.shape,np.float32)
        accepted=echo[rr,cc]&np.isfinite(score[rr,cc])
        rz[inside]=np.where(accepted,z[rr,cc],np.nan);rs[inside]=np.where(accepted,score[rr,cc],0)
        assert np.all(qgood[rr,cc][accepted])
        result.append((rz,rs))
    # Counts are distinct native OPERA pixels within the mapped satellite domain.
    domain=np.zeros(known.shape,bool);_,rr,cc=mappings[0];domain[rr,cc]=True
    observed=domain&known;echoes=observed&~und
    stats=dict(time=t.isoformat(),qi_threshold=QI_MIN,observed_native_pixels=int(observed.sum()),trusted_native_pixels=int((observed&qgood).sum()))
    for threshold in (5,40,50):
        original=echoes&(z>=threshold)
        stats[f'echo_ge{threshold}_before_qi']=int(original.sum())
        stats[f'echo_ge{threshold}_after_qi']=int((original&qgood).sum())
    stats['selected_visible_native_pixels']=int((echoes&qgood&np.isfinite(score)&(score>0)).sum())
    atomic(OUT/'qi_audit'/f'{t:%Y%m%dT%H%M}.json',stats)
    radar_io.chunk.cache_clear();radar_io.payload.cache_clear()
    return result


def radar_rgba(z,score,cmap,norm,alpha):
    rgba=cmap(norm(np.nan_to_num(z,nan=0))).astype(np.float32)
    rgba[...,3]=np.where(np.isfinite(z),np.nan_to_num(score,nan=0)*alpha,0)
    return rgba


def rdt_rgba(labels,ids,valid,alpha=RDT_ALPHA):
    # Same native 7-to-5 grouping and exact palette as the Ianos teacher panel.
    # Missing observations stay unknown; background is transparent for the BTD overlay.
    labels=np.asarray(labels);valid=np.asarray(valid,bool)
    if np.any(valid & (labels>6)):raise ValueError('Unexpected native RDT class')
    grouped=NATIVE_TO_FIVE[np.where(valid,labels,0)]
    rgba=np.zeros((*labels.shape,4),np.float32)
    show=valid & (grouped>0)
    rgba[show,:3]=RDT_COLORS[grouped[show]]
    rgba[show,3]=alpha
    return rgba


def top_rdt(rgba):
    value=rgba.copy();value[...,3]=np.where(value[...,3]>0,TOP_RDT_ALPHA,0)
    return value


def top_radar(z,score):
    value=radar_rgba(z,score,old.DBZH_COLORS,old.DBZH_SCALE,1.)
    value[...,3]=(np.isfinite(z)&np.isfinite(score)&(score>0)).astype(np.float32)
    return value


def fields_for_frame(a,rdt,echo,crop,palette):
    diff=a[0]-a[4]
    return [diff,top_rdt(rdt),top_radar(*echo[0]),diff[crop],a[4][crop],radar_rgba(*echo[1],*palette,1.),diff[crop],rdt[crop],radar_rgba(*echo[1],old.DBZH_COLORS,old.DBZH_SCALE,RADAR_ALPHA)]


def build_figure(g,event,first,rdt,radars,palette):
    x,y=g['x'],g['y'];dx=old.check_grid(x);dy=old.check_grid(y)
    extent=(float(x[0]-dx),float(x[-1]+dx),float(y[-1]-dy),float(y[0]+dy))
    crop,crop_extent=old.event_crop(event,x,y,CROP,dx,dy)
    fig=plt.figure(figsize=(15,11.5))
    top=fig.add_axes([.035,.425,.93,.53],projection=old.RSS_MAP)
    axes=[fig.add_axes([left,.095,.28,.29],projection=old.RSS_MAP) for left in (.045,.36,.675)]
    diff=first[0]-first[4];left,centre,right=axes
    images=[]
    images.append(old.layer(top,diff,extent,old.BTD_COLORS,old.BTD_SCALE))
    im=top.imshow(top_rdt(rdt),extent=extent,origin='upper',transform=old.RSS_MAP,interpolation='nearest');images.append(im)
    im=top.imshow(top_radar(*radars[0]),extent=extent,origin='upper',transform=old.RSS_MAP,interpolation='nearest');images.append(im)
    old.map_context(top,extent)
    x0,x1,y0,y1=crop_extent
    for color,width in (('#18212e',3),('white',1.3)):
        top.add_patch(Rectangle((x0,y0),x1-x0,y1-y0,facecolor='none',edgecolor=color,linewidth=width,transform=old.RSS_MAP,zorder=6))
    images.append(old.layer(left,diff[crop],crop_extent,old.BTD_COLORS,old.BTD_SCALE))
    images.append(old.layer(centre,first[4][crop],crop_extent,'gray_r',old.IR_SCALE))
    images.append(centre.imshow(radar_rgba(*radars[1],*palette,1.),extent=crop_extent,origin='upper',transform=old.RSS_MAP,interpolation='nearest'))
    images.append(old.layer(right,diff[crop],crop_extent,old.BTD_COLORS,old.BTD_SCALE))
    images.append(right.imshow(rdt[crop],extent=crop_extent,origin='upper',transform=old.RSS_MAP,interpolation='nearest'))
    images.append(right.imshow(radar_rgba(*radars[1],old.DBZH_COLORS,old.DBZH_SCALE,RADAR_ALPHA),extent=crop_extent,origin='upper',transform=old.RSS_MAP,interpolation='nearest'))
    for ax,title in zip(axes,('WV 6.2 − IR 10.8 · solo radiometria','IR 10.8 + radar EUMETNET','WV − IR + radar verde + RDT')):
        old.map_context(ax,crop_extent,borders=False);ax.set_title(title,fontsize=11,pad=7)
    scales=[(old.BTD_COLORS,old.BTD_SCALE,old.BTD_TICKS,'WV 6.2 − IR 10.8 [K]'),(*palette,[0,12,24,34,40,45,50],'OPERA DBZH [dBZ] · EUMETNET'),(old.DBZH_COLORS,old.DBZH_SCALE,[5,20,35,50,65],'OPERA DBZH [dBZ] · verde')]
    for left_x,(cm,norm,ticks,labeltext) in zip((.055,.37,.685),scales):
        bar=fig.colorbar(ScalarMappable(norm=norm,cmap=cm),cax=fig.add_axes([left_x,.063,.26,.012]),orientation='horizontal',ticks=ticks,extend='both' if labeltext.startswith('WV 6.2') else 'neither')
        bar.ax.tick_params(labelsize=8);bar.set_label(labeltext,fontsize=9)
    fig.text(.5,.414,'Radar: QI ≥0.5, nucleo ≥50 dBZ, supporto ≥40 dBZ  |  RDT a 5 classi  |  crop 96×96 pixel SEVIRI',ha='center',fontsize=9.2)
    handles=[Patch(facecolor=c,edgecolor='#64748b',label=n) for c,n in zip(RDT_PALETTE,RDT_NAMES)]
    fig.legend(handles=handles,loc='lower center',bbox_to_anchor=(.5,.012),ncol=5,frameon=False,fontsize=8.5,handlelength=1.3,columnspacing=1.5)
    fig.text(.5,.004,'WV-IR: -10 / +10 K, estremi saturi | QI <0.5 escluso | alpha radar alto 1, destro 0.85; RDT alto 0.62, destro 0.45',ha='center',fontsize=9)
    title=fig.suptitle('',y=.983,fontsize=12)
    # Verify the requested panel composition before each render.
    assert len(left.images)==1, 'The radiometric crop must have no label overlays'
    np.testing.assert_equal(np.asarray(left.images[0].get_array()),diff[crop])
    assert len(centre.images)==2 and centre.images[0].get_cmap().name=='gray_r'
    assert len(right.images)==3
    assert set(np.unique(np.asarray(images[2].get_array())[...,3])).issubset({0.,1.})
    return fig,images,crop,crop_extent,title


def render_video(event,g):
    output=Path(event['output']);meta=output.with_suffix('.json')
    if output.exists() and meta.exists():return json.loads(meta.read_text(encoding='utf-8'))
    slots=timeline(event);frames=Frames(g);palette=eumetnet_palette();x,y=g['x'],g['y']
    crop,ce=old.event_crop(event,x,y,CROP,old.check_grid(x),old.check_grid(y))
    mappings=[old.indices_on_radar(x,y,2000),old.crop_radar_mapping(ce,2000)]
    def data(t):
        a,_=frames.load(t)
        with np.load(CACHE_OUT/'rdt'/event['event_id']/f'{t:%Y%m%dT%H%M}.npz') as f:
            if str(f['time'])!=t.isoformat():raise ValueError('RDT timestamp mismatch')
            rgba=rdt_rgba(f['semantic_label'],f['cell_id'],f['valid'])
        return a,rgba,radar_layers(t,mappings)
    tick=time.monotonic();a,rdt,echo=data(slots[0]);fig,artists,crop,_,title=build_figure(g,event,a,rdt,echo,palette)
    temp=output.with_suffix('.part.mp4');writer=CachedReviewWriter(fps=2,codec='libx264',extra_args=['-preset','fast','-crf','19','-pix_fmt','yuv420p','-movflags','+faststart'])
    if not shutil.which('ffmpeg'):
        import imageio_ffmpeg
        plt.rcParams['animation.ffmpeg_path']=imageio_ffmpeg.get_ffmpeg_exe()
    try:
        # Save a readable frame near the original anchor as the review poster.
        anchor=datetime.fromisoformat(event['timestamp_utc']);poster_t=min(slots,key=lambda t:abs(t-anchor))
        a0,r0,e0=data(poster_t);diff=a0[0]-a0[4]
        fields=fields_for_frame(a0,r0,e0,crop,palette)
        for artist,field in zip(artists,fields):artist.set_data(field)
        title.set_text(f"{event['event_id']} · {poster_t:%Y-%m-%d %H:%M} UTC · QI ≥0.5 · WV-IR ±10 K · RDT_original")
        fig.savefig(output.with_suffix('.png'),dpi=120)
        with writer.saving(fig,str(temp),dpi=120):
            for i,t in enumerate(slots):
                a,rdt,echo=data(t);diff=a[0]-a[4]
                fields=fields_for_frame(a,rdt,echo,crop,palette)
                for artist,field in zip(artists,fields):artist.set_data(field)
                title.set_text(f"{event['event_id']} · {t:%Y-%m-%d %H:%M} UTC · QI ≥0.5 · WV-IR ±10 K · RDT_original · {i+1}/{len(slots)}")
                writer.grab_frame()
                atomic(OUT/'render_progress'/f"{event['event_id']}.json",dict(event_id=event['event_id'],completed=i+1,total=len(slots),elapsed_s=round(time.monotonic()-tick,1)))
        temp.replace(output)
    finally:plt.close(fig);frames.close()
    # Decode the entire stream to detect corruption and encoder pipe failures.
    ffmpeg=shutil.which('ffmpeg') or plt.rcParams['animation.ffmpeg_path']
    check=subprocess.run([ffmpeg,'-v','error','-i',str(output),'-f','null','-'],capture_output=True,text=True)
    if check.returncode or check.stderr.strip():raise RuntimeError('Video decode failed: '+check.stderr[:300])
    report=dict(event_id=event['event_id'],video=str(output),poster=str(output.with_suffix('.png')),frames=len(slots),fps=2,duration_s=len(slots)/2,start=slots[0].isoformat(),end=slots[-1].isoformat(),resolution=[1800,1380],render_s=round(time.monotonic()-tick,1),full_decode_verified=True,bytes=output.stat().st_size,rdt_source='RDT_original',rdt_scheme='GEN',rdt_palette=RDT_PALETTE,rdt_class_mapping=NATIVE_TO_FIVE.tolist(),rdt_alpha=RDT_ALPHA,rdt_left_alpha=RDT_LEFT_ALPHA,rdt_top_alpha=TOP_RDT_ALPHA,radar_top_alpha=1.,left_panel="BTD only, no RDT or radar",centre_panel="IR108 gray_r 205..295 K plus EUMETNET radar",blend_mode="normal alpha",radar_qi_threshold=QI_MIN,btd_display_limits_k=[-10,10],btd_display_clipped=True,crop_native_seviri_pixels=CROP,radar_core=CORE_KW,radar_alpha=RADAR_ALPHA)
    atomic(meta,report);return report


def worker(event):
    g=geometry();labels_for_event(event,g);result=render_video(event,g)
    print(json.dumps(dict(event_id=event['event_id'],stage='completed',video=result['video'])),flush=True)
    return result


def gallery(rows):
    parts=['<!doctype html><html lang="it"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>10 eventi OPERA + RDT - QI 0.5, BTD -10 / +10 K</title><style>body{font:17px system-ui;max-width:1450px;margin:26px auto;padding:0 20px;color:#142438}video{width:100%;background:#ddd}article{margin:40px 0;border-top:1px solid #ccc;padding-top:16px}a{color:#1c5d86}.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(240px,1fr));gap:16px}.grid img{width:100%}.grid a{text-decoration:none;border:1px solid #ccd5df;padding:8px}article img{max-width:100%}summary{cursor:pointer;padding:10px}</style><h1>10 eventi OPERA + RDT: QI >=0.5 e BTD -10 / +10 K</h1><p>In alto: WV6.2-IR10.8 con radar verde opaco (alpha 1) e RDT (0.62). In basso a sinistra: soltanto WV6.2-IR10.8, senza radar o RDT. Al centro: IR10.8 grigio e radar EUMETNET. A destra: WV6.2-IR10.8, RDT (0.45) e radar verde (0.85 massimo, modulato dalla maschera sfumata). Fusione normale con alpha; nessuna modalita Multiply.</p><p>Stessi 10 eventi, finestre temporali e dati della prova precedente. Radar: nucleo >=50 dBZ, supporto >=40 dBZ, chiusura 4 km, sfumatura sigma 4 km, QI >=0.5 applicato a nuclei, supporto, propagazione e visualizzazione; QI basso o mancante resta non osservabile per questa prova. WV-IR: scala -10 / +10 K, bianco a zero, saturazione blu/rossa oltre i limiti. RDT_original GEN sul dominio completo a 5 minuti con 90 minuti di storia. Video a 15 minuti, senza interpolazioni temporali; crop nativo 96x96 pixel. Palette RDT a cinque classi, secondo il confronto Ianos; calcolo RDT_original, distinto dal teacher combinato Ianos.</p><p><a href="../videos_rdt_original_core50_support40_trial10_alpha_cleanleft_v5_20261209/index.html">Apri il confronto precedente: scala -80 / +20 K, senza taglio QI</a></p><nav class="grid">']
    for row in rows:
        poster=Path(row['poster']).name
        parts.append(f'<a href="#{row["event_id"]}"><b>{row["event_id"]}</b> - {row["start"][:10]}<img loading="lazy" src="{html.escape(poster)}" alt="{row["event_id"]}"></a>')
    parts.append('</nav>')
    for row in rows:
        video=Path(row['video']).name;poster=Path(row['poster']).name
        parts.append(f'<article id="{row["event_id"]}"><h2>{row["event_id"]}</h2><p>{row["start"]} - {row["end"]} UTC | {row["frames"]} osservazioni</p><video controls preload="none" poster="{html.escape(poster)}"><source src="{html.escape(video)}" type="video/mp4"></video><p><a href="{html.escape(video)}">Apri MP4</a> | <a href="{html.escape(poster)}">Apri immagine a risoluzione completa</a> | <a href="#">Torna all’indice</a></p><details><summary>Mostra immagine statica</summary><img loading="lazy" src="{html.escape(poster)}" alt="{row["event_id"]}"></details></article>')
    (OUT/'index.html').write_text('\n'.join(parts)+'</html>',encoding='utf-8')


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--workers',type=int,default=2);parser.add_argument('--benchmark',type=int);parser.add_argument('--only');parser.add_argument('--prepare-only',action='store_true');args=parser.parse_args()
    plan,g=prepare();eumetnet_palette()
    if args.prepare_only:print(json.dumps(dict(events=len(plan),rdt_frames=sum(e['rdt_frames'] for e in plan),video_frames=sum(e['video_frames'] for e in plan))));return
    if args.benchmark:print(json.dumps(labels_for_event(plan[0],g,limit=args.benchmark)));return
    jobs=[e for e in plan if not args.only or e['event_id']==args.only]
    completed=[];failures={};tick=time.monotonic()
    atomic(OUT/'progress.json',dict(status='running',requested_videos=len(jobs),completed=0,failed=0))
    with ProcessPoolExecutor(max_workers=args.workers,mp_context=multiprocessing.get_context('spawn')) as pool:
        tasks={pool.submit(worker,e):e for e in jobs}
        for task in as_completed(tasks):
            event=tasks[task]
            try:completed.append(task.result())
            except Exception as error:failures[event['event_id']]=repr(error);print(json.dumps(dict(event_id=event['event_id'],error=repr(error))),flush=True)
            atomic(OUT/'progress.json',dict(status='running',requested_videos=len(jobs),completed=len(completed),failed=len(failures),failures=failures,elapsed_s=round(time.monotonic()-tick,1)))
            gallery(sorted(completed,key=lambda r:r['event_id']))
    state=dict(status='complete' if not failures else 'failed',requested_videos=len(jobs),completed=len(completed),failed=len(failures),failures=failures,elapsed_s=round(time.monotonic()-tick,1))
    atomic(OUT/'progress.json',state);print(json.dumps(state),flush=True)
    if failures:raise SystemExit(1)


if __name__=='__main__':main()
