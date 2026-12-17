"""Re-evaluate and render the 100 diagnostic clips with strict QI and opaque contours.

RDT_original masks are reused unchanged. Agreement is measured inside each
event crop, on native 2-km OPERA centres, against convective RDT classes only.
This diagnostic selection is separate from all self-supervised manifests.
"""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ.setdefault(k,'1')
import sys,json,time,hashlib,html,csv,argparse,multiprocessing,subprocess
from pathlib import Path
from datetime import datetime
from concurrent.futures import ProcessPoolExecutor,as_completed
from collections import Counter
import numpy as np
import pandas as pd
import contourpy
from scipy.ndimage import label
from pyproj import Transformer
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D
from matplotlib.cm import ScalarMappable
from matplotlib.patches import Rectangle

BASE=Path(__file__).parent
sys.path.insert(0,str(BASE))
import render_examples100 as source
m=source.m
OLD=source.OUT
OUT=BASE/'examples100_qi_gt050_contours_overlap20_20261214'
m.OUT=OUT
RADAR_COLOR='#00b050'
CONFIG=dict(qi_threshold=.5,qi_comparison='>',qi_tolerance=0.,
            radar_core=m.CORE_KW,radar_contour_membership_level=.5,
            overlap_fraction=.2,consecutive_frames=2,min_common_rdt_coverage=.95,
            rdt_convective_native_classes=[2,3,4,5,6],
            metric_grid='native OPERA 2 km, pixel centres inside the event SEVIRI crop',
            metric_denominator='selected radar area with valid RDT observation',
            rdt_resampling='nearest native SEVIRI pixel; no interpolation of labels',
            rdt_source='RDT_original, unchanged cached full-domain labels',
            radar_contour_geometry='0.5 contour of existing 50/40 soft envelope, strict QI gate',
            contour_alpha=1.,rdt_fill=False,radar_top_and_right_fill=False,
            radar_centre='opaque EUMETNET DBZH inside the same selected radar mask',
            btd_display_limits_k=[-10,10],crop_native_seviri_pixels=96,
            cached_frame_format=1)

def read(p): return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def atomic(p,v): source.robust_atomic(p,v)
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def cases():
    plan=read(OLD/'selection_plan.json');source.load_index();result=[]
    for ref,seq in ((True,plan['reference_cases']),(False,plan['new_cases'])):
        for event in seq:
            e=dict(event)
            old_meta=read(Path(e['output']).with_suffix('.json') if ref else OLD/'videos'/f"{e['event_id']}.json")
            e['rdt_cache']=str(m.CACHE_OUT/'rdt'/e['event_id'] if ref else OLD/'rdt'/old_meta['rdt_cache_group'])
            e['grid_key']=source.FRAMES[pd.Timestamp(e['timestamp_utc']).value][2]
            e['is_reference']=ref
            result.append(e)
    assert len(result)==100 and len({e['event_id'] for e in result})==100
    return result

def paths(e,t): return OUT/'frames'/e['event_id']/f'{t:%Y%m%dT%H%M}.npz'
def metric_path(e): return OUT/'metrics'/f"{e['event_id']}.json"

def segments(x,y,z,valid=None):
    if not np.any(z) or np.all(z): return []
    field=np.asarray(z,float)
    if valid is not None: field=np.ma.array(field,mask=~valid)
    return contourpy.contour_generator(x=x,y=y,z=field,corner_mask=False,name='serial').lines(.5)

def pack(data,name,lines):
    sizes=np.array([len(a) for a in lines],np.int32)
    data[name+'_points']=np.concatenate(lines) if lines else np.empty((0,2),np.float64)
    data[name+'_offsets']=np.r_[0,np.cumsum(sizes)].astype(np.int32)

def unpack(data,name):
    p,o=data[name+'_points'],data[name+'_offsets']
    return [p[a:b] for a,b in zip(o[:-1],o[1:])]

def reproject_lines(lines,transformer):
    if not lines:return []
    sizes=[len(a) for a in lines];p=np.concatenate(lines)
    x,y=transformer.transform(p[:,0],p[:,1]);p=np.column_stack([x,y])
    assert np.isfinite(p).all()
    edges=np.r_[0,np.cumsum(sizes)]
    return [p[a:b] for a,b in zip(edges[:-1],edges[1:])]

def crop_geometry(e,g):
    crop,extent=m.old.event_crop(e,g['x'],g['y'],96,m.old.check_grid(g['x']),m.old.check_grid(g['y']))
    mapping=m.old.crop_radar_mapping(extent,2000)
    _,rr,cc=mapping
    r0,r1,c0,c1=int(rr.min()),int(rr.max())+1,int(cc.min()),int(cc.max())+1
    yy,xx=np.meshgrid(-(np.arange(r0,r1)+.5)*2000,(np.arange(c0,c1)+.5)*2000,indexing='ij')
    sx,sy=Transformer.from_crs(m.old.OPERA_CRS,m.old.RSS_CRS,always_xy=True).transform(xx,yy)
    inside=np.isfinite(sx)&np.isfinite(sy)&(sx>=extent[0])&(sx<=extent[1])&(sy>=extent[2])&(sy<=extent[3])
    ix=np.rint((sx-g['x'][0])/(g['x'][1]-g['x'][0])).astype(int)
    iy=np.rint((sy-g['y'][0])/(g['y'][1]-g['y'][0])).astype(int)
    inside &= (ix>=0)&(ix<len(g['x']))&(iy>=0)&(iy<len(g['y']))
    ix=np.clip(ix,0,len(g['x'])-1);iy=np.clip(iy,0,len(g['y'])-1)
    return crop,extent,mapping,(slice(r0,r1),slice(c0,c1)),inside,iy,ix

def overlap_stats(radar,rdt_conv,rdt_valid,inside):
    all_radar=radar&inside
    common=inside&rdt_valid
    r=radar&common;c=rdt_conv&common;intersection=r&c
    nr,nc,ni=int(r.sum()),int(c.sum()),int(intersection.sum())
    coverage=nr/int(all_radar.sum()) if all_radar.any() else 0.
    frac=ni/nr if nr else 0.
    return dict(radar_km2=nr*4,rdt_convective_km2=nc*4,intersection_km2=ni*4,
                radar_overlap_fraction=frac,rdt_overlap_fraction=ni/nc if nc else 0.,
                iou=ni/int((r|c).sum()) if (r|c).any() else 0.,
                radar_common_observation_fraction=coverage,
                meets_overlap=bool(nr and frac>=CONFIG['overlap_fraction'] and coverage>=CONFIG['min_common_rdt_coverage']))

def decide(rows):
    run=best=0;previous=None
    for r in rows:
        t=pd.Timestamp(r['time'])
        consecutive=previous is not None and (t-previous).total_seconds()==900
        run=(run+1 if consecutive else 1) if r['meets_overlap'] else 0
        best=max(best,run);previous=t
    return best>=CONFIG['consecutive_frames'],best

def audit_case(e):
    target=metric_path(e)
    if target.exists():
        old=read(target)
        if old['config']!=CONFIG:raise RuntimeError('Changed audit configuration')
        if all(paths(e,t).exists() for t in source.timeline(e)):return old
    g=dict(np.load(source.geometry_path(e['grid_key'])))
    crop,extent,mapping,box,inside,iy,ix=crop_geometry(e,g)
    rx=(np.arange(1900)+.5)*2000;ry=-(np.arange(2200)+.5)*2000
    transform=Transformer.from_crs(m.old.OPERA_CRS,m.old.RSS_CRS,always_xy=True)
    rows=[];began=time.monotonic()
    for t in source.timeline(e):
        rdtpath=Path(e['rdt_cache'])/f'{t:%Y%m%dT%H%M}.npz'
        with np.load(rdtpath) as d:
            if str(d['time'])!=t.isoformat():raise ValueError('RDT timestamp mismatch')
            labels=d['semantic_label'];valid=d['valid'].astype(bool)
        assert labels.shape==valid.shape==(len(g['y']),len(g['x']))
        assert np.isin(labels[valid],np.arange(7)).all()
        radarpath=m.old.radar_path('odyssey',t)
        zm,qm,zc,qc=m.radar_io.metadata(str(radarpath))
        zraw=m.radar_io.read_region(str(radarpath),'dataset1/data1/data',(0,2200,0,1900),zc)
        qraw=m.radar_io.read_region(str(radarpath),'dataset2/data1/data',(0,2200,0,1900),qc)
        known=np.isfinite(zraw)&(zraw!=zm['nodata']);und=known&(zraw==zm['undetect'])
        z=zraw*zm['gain']+zm['offset'];q=qraw*qm['gain']+qm['offset']
        known &= und|(np.isfinite(z)&(z>=-100)&(z<=95))
        qgood=np.isfinite(q)&(q>.5)&(q<=1)
        for key in ('nodata','undetect'):
            if key in qm:qgood &= qraw!=qm[key]
        score=m.strict_qi_envelope(np.where(und,-100,z),known,qgood)
        selected=known&~und&qgood&(z>=5)&np.isfinite(score)&(score>=.5)
        assert np.all(q[selected]>.5)
        row=overlap_stats(selected[box],labels[iy,ix]>=2,valid[iy,ix],inside)
        raw45=inside&known[box]&~und[box]&qgood[box]&(z[box]>=45)
        marks,_=label(raw45,structure=np.ones((3,3),bool));counts=np.bincount(marks.ravel())
        seedids=np.unique(marks[raw45&(z[box]>=50)]);seedids=seedids[seedids>0]
        row.update(time=t.isoformat(),largest_connected_ge45_with_core50_km2=int(max(counts[seedids],default=0)*4),
                   min_qi_selected=float(q[selected].min()) if selected.any() else None,
                   selected_qi_equal050=int(np.sum(selected&(q==.5))),
                   radar_path=str(radarpath),radar_sha256=hashlib.sha256(m.radar_io.payload(str(radarpath))).hexdigest(),
                   rdt_cache=str(rdtpath),rdt_sha256=sha(rdtpath))
        assert row['selected_qi_equal050']==0
        data={}
        grouped=m.NATIVE_TO_FIVE[np.where(valid,labels,0)]
        for k in range(1,5):pack(data,f'rdt{k}',segments(g['x'],g['y'],grouped==k,valid))
        pack(data,'radar',reproject_lines(segments(rx,ry,selected),transform))
        good,rr,cc=mapping;image=np.full(good.shape,np.nan,np.float32)
        image[good]=np.where(selected[rr,cc],z[rr,cc],np.nan)
        data['radar_crop_z']=image;data['time']=np.array(t.isoformat())
        path=paths(e,t);path.parent.mkdir(parents=True,exist_ok=True)
        temp=path.with_suffix('.part.npz');np.savez_compressed(temp,**data);temp.replace(path)
        rows.append(row)
        m.radar_io.chunk.cache_clear();m.radar_io.payload.cache_clear()
    accepted,best=decide(rows)
    result=dict(event_id=e['event_id'],accepted=accepted,longest_overlap_run_frames=best,
                max_overlap_fraction=max(r['radar_overlap_fraction'] for r in rows),
                frames=rows,config=CONFIG,audit_seconds=round(time.monotonic()-began,2),
                note='Original area/duration selection is provenance; remaining strict-QI areas are reported without claiming the old 200 km2 guarantee survives.')
    atomic(target,result)
    print(json.dumps(dict(stage='audit_ready',event_id=e['event_id'],accepted=accepted)),flush=True)
    return result

class ContourWriter(m.CachedReviewWriter):
    def setup(self,*args,**kwargs):
        super().setup(*args,**kwargs)
        for ax,artists in self._moving:
            for artist in ax.collections:
                if isinstance(artist,LineCollection):artist.set_animated(True);artists.append(artist)
            artists.sort(key=lambda a:a.get_zorder())

def frame(e,t):
    with np.load(paths(e,t)) as f:return {k:f[k] for k in f.files}

def radar_rgba(z,palette):
    cmap,norm=palette;rgba=cmap(norm(np.nan_to_num(z,nan=0))).astype(np.float32)
    rgba[...,3]=np.isfinite(z).astype(np.float32)
    return rgba

def figure(g,e,a,data,palette):
    x,y=g['x'],g['y'];dx=m.old.check_grid(x);dy=m.old.check_grid(y)
    extent=(x[0]-dx,x[-1]+dx,y[-1]-dy,y[0]+dy)
    crop,ce=m.old.event_crop(e,x,y,96,dx,dy)
    fig=m.plt.figure(figsize=(15,11.5))
    top=fig.add_axes([.035,.425,.93,.53],projection=m.old.RSS_MAP)
    left,centre,right=[fig.add_axes([l,.095,.28,.29],projection=m.old.RSS_MAP) for l in (.045,.36,.675)]
    diff=a[0]-a[4]
    images=[m.old.layer(top,diff,extent,m.old.BTD_COLORS,m.old.BTD_SCALE),
            m.old.layer(left,diff[crop],ce,m.old.BTD_COLORS,m.old.BTD_SCALE),
            m.old.layer(centre,a[4][crop],ce,'gray_r',m.old.IR_SCALE),
            centre.imshow(radar_rgba(data['radar_crop_z'],palette),extent=ce,origin='upper',transform=m.old.RSS_MAP,interpolation='nearest'),
            m.old.layer(right,diff[crop],ce,m.old.BTD_COLORS,m.old.BTD_SCALE)]
    outlines=[]
    for ax,width in ((top,.65),(right,1.15)):
        for k in range(1,5):
            artist=LineCollection(unpack(data,f'rdt{k}'),colors=[m.RDT_PALETTE[k]],linewidths=width,alpha=1.,zorder=4,transform=m.old.RSS_MAP)
            ax.add_collection(artist);outlines.append((artist,f'rdt{k}'))
        artist=LineCollection(unpack(data,'radar'),colors=[RADAR_COLOR],linewidths=width+.15,alpha=1.,zorder=5,transform=m.old.RSS_MAP)
        ax.add_collection(artist);outlines.append((artist,'radar'))
    m.old.map_context(top,extent)
    x0,x1,y0,y1=ce
    for color,width in (('#18212e',3),('white',1.3)):
        top.add_patch(Rectangle((x0,y0),x1-x0,y1-y0,fill=False,edgecolor=color,linewidth=width,transform=m.old.RSS_MAP,zorder=6))
    for ax,title in ((left,'WV 6.2 − IR 10.8 · solo radiometria'),(centre,'IR 10.8 + radar EUMETNET'),(right,'WV − IR + contorni RDT e radar')):
        m.old.map_context(ax,ce,borders=False);ax.set_title(title,fontsize=11,pad=7)
    for pos,cmap,norm,ticks,text in ((.055,m.old.BTD_COLORS,m.old.BTD_SCALE,[-10,-5,0,5,10],'WV 6.2 − IR 10.8 [K]'),(.37,*palette,[0,12,24,34,40,45,50],'OPERA DBZH [dBZ] · EUMETNET')):
        bar=fig.colorbar(ScalarMappable(norm=norm,cmap=cmap),cax=fig.add_axes([pos,.063,.26,.012]),orientation='horizontal',ticks=ticks,extend='both' if pos==.055 else 'neither')
        bar.ax.tick_params(labelsize=8);bar.set_label(text,fontsize=9)
    fig.text(.815,.065,'Verde: contorno radar 50/40 dBZ\nQI >0,5 · livello maschera 0,5',ha='center',fontsize=10,color='#006b32')
    fig.text(.5,.414,'QI >0,5 · contorni opachi α=1 · radar nucleo 50 / supporto 40 dBZ · crop nativo 96×96 SEVIRI',ha='center',fontsize=9.5)
    handles=[Line2D([0],[0],color=m.RDT_PALETTE[k],lw=1.8,label=m.RDT_NAMES[k]) for k in range(1,5)]
    handles.append(Line2D([0],[0],color=RADAR_COLOR,lw=1.8,label='Radar'))
    fig.legend(handles=handles,loc='lower center',bbox_to_anchor=(.5,.012),ncol=5,frameon=False,fontsize=9)
    fig.text(.5,.004,'WV−IR: −10 / +10 K, bianco a zero · RDT_original · nessun riempimento RDT o radar nei pannelli sopra/destra',ha='center',fontsize=9)
    title=fig.suptitle('',y=.983,fontsize=12)
    assert len(top.images)==len(left.images)==len(right.images)==1 and len(centre.images)==2
    assert all(c.get_alpha()==1 for c,_ in outlines)
    return fig,images,outlines,crop,title

def render_case(e,preview=False):
    movie=OUT/'videos'/f"{e['event_id']}.mp4";meta=movie.with_suffix('.json')
    if meta.exists() and movie.exists() and not preview:return read(meta)
    audit=read(metric_path(e));times=source.timeline(e);g=dict(np.load(source.geometry_path(e['grid_key'])))
    reader=source.IndexedFrames(g,e['grid_key']);palette=m.eumetnet_palette();movie.parent.mkdir(parents=True,exist_ok=True)
    ranked=sorted(audit['frames'],key=lambda r:(r['meets_overlap'],r['intersection_km2'],r['radar_overlap_fraction']),reverse=True)
    poster_t=datetime.fromisoformat(ranked[0]['time']) if audit['accepted'] else min(times,key=lambda t:abs(t-datetime.fromisoformat(e['timestamp_utc'])))
    a,valid=reader.load(poster_t);data=frame(e,poster_t);fig,images,outlines,crop,title=figure(g,e,a,data,palette)
    def update(t):
        a,valid=reader.load(t)
        if not valid[crop].all():raise ValueError('Invalid native satellite crop')
        data=frame(e,t);diff=a[0]-a[4]
        for im,field in zip(images,[diff,diff[crop],a[4][crop],radar_rgba(data['radar_crop_z'],palette),diff[crop]]):im.set_data(field)
        for artist,name in outlines:artist.set_segments(unpack(data,name))
        stats=next(r for r in audit['frames'] if r['time']==t.isoformat())
        title.set_text(f"{e['event_id']} | {t:%Y-%m-%d %H:%M} UTC | QI >0.5 | radar ∩ RDT / radar: {stats['radar_overlap_fraction']:.0%}")
    tick=time.monotonic()
    try:
        update(poster_t)
        poster=movie.with_suffix('.preview.png' if preview else '.png');fig.savefig(poster,dpi=120)
        if preview:return dict(poster=str(poster))
        writer=ContourWriter(fps=2,codec='libx264',extra_args=['-threads','1','-preset','fast','-crf','19','-pix_fmt','yuv420p','-movflags','+faststart'])
        temp=movie.with_suffix('.part.mp4')
        with writer.saving(fig,str(temp),dpi=120):
            for t in times:update(t);writer.grab_frame()
        temp.replace(movie)
    finally:m.plt.close(fig);reader.close()
    check=subprocess.run(['ffmpeg','-v','error','-i',str(movie),'-f','null','-'],capture_output=True,text=True)
    if check.returncode or check.stderr.strip():raise RuntimeError('Full MP4 decode failed: '+check.stderr[:300])
    result=dict(event_id=e['event_id'],year=e['timestamp_utc'][:4],video=str(movie),poster=str(movie.with_suffix('.png')),
                start=times[0].isoformat(),end=times[-1].isoformat(),frames=len(times),fps=2,poster_time=poster_t.isoformat(),
                accepted=audit['accepted'],longest_overlap_run_frames=audit['longest_overlap_run_frames'],
                max_overlap_fraction=audit['max_overlap_fraction'],full_decode_verified=True,
                contour_alpha=1.,rdt_filled=False,radar_qi_comparison='>',radar_qi_threshold=.5,
                source_event=e,render_seconds=round(time.monotonic()-tick,2),bytes=movie.stat().st_size)
    atomic(meta,result);print(json.dumps(dict(stage='video_ready',event_id=e['event_id'],accepted=audit['accepted'])),flush=True)
    return result

def publish(all_cases,stage,errors=None):
    audits=[read(metric_path(e)) for e in all_cases if metric_path(e).exists()]
    rows=[read(p) for p in (OUT/'videos').glob('*.json')] if (OUT/'videos').exists() else []
    visible=sorted((r for r in rows if r['accepted']),key=lambda r:(r['year'],r['start']))
    status=dict(stage=stage,total_cases=len(all_cases),audited=len(audits),overlap_selected=sum(a['accepted'] for a in audits),
                videos_complete=len(rows),selected_videos_ready=len(visible),errors=errors or {})
    atomic(OUT/'progress.json',status)
    text=['<!doctype html><html lang="it"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>OPERA e RDT: QI strettamente >0,5</title><style>body{font:17px system-ui;max-width:1450px;margin:25px auto;padding:0 20px;color:#142438}video,article img{width:100%}.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(230px,1fr));gap:15px}.grid img{width:100%}article{margin:35px 0;border-top:1px solid #ccc;padding-top:10px}a{color:#185b83}select{font:inherit}</style>',
          '<h1>OPERA–RDT: contorni e QI &gt;0,5</h1>',
          f'<p><b>{len(visible)} eventi selezionati pronti</b>. Rivalutati {len(audits)}/100 casi; rigenerati {len(rows)}/100 video. La galleria mostra solo i casi con almeno il 20% dell’area radar sovrapposta alle classi convettive RDT in almeno due frame consecutivi (15 minuti reali fra i frame).</p>',
          '<p>Accordo misurato nel crop dell’evento, sulla griglia radar nativa da 2 km; classi RDT: sviluppo, maturità/decadimento e overshooting top. La nube fredda non convettiva blu è disegnata, ma non conta come accordo convettivo. Il denominatore è l’area radar con osservazione RDT valida; occorre una copertura comune ≥95%. RDT è riportato con vicino più prossimo, senza interpolare le classi.</p>',
          '<p>In alto e nel crop destro: WV6.2−IR10.8 con soli contorni RDT nei colori originali e radar verde, tutti con alpha 1. A sinistra: radiometria pulita. Al centro: IR10.8 grigio e dBZ opachi con palette EUMETNET. Scala WV−IR −10/+10 K, bianco a zero. Radar: nucleo 50/supporto 40 dBZ, chiusura 4 km e sfumatura 4 km invariati; contorno al livello 0,5 della maschera. QI &gt;0,5 applicato prima della selezione e anche alla visualizzazione. Zone escluse o mancanti non sono esempi negativi.</p>',
          '<p>L’area residua dopo il nuovo QI è riportata nei CSV: non si attribuisce automaticamente ai nuovi campioni il vecchio requisito di 200 km² per 45 minuti. Questa selezione serve al confronto visivo, non certifica la convezione né costruisce un manifest SSL.</p>',
          '<p><a href="event_selection.csv">Esiti di tutti i 100 eventi</a> | <a href="frame_overlap.csv">Misure per frame</a> | <a href="protocol.json">Criteri</a> | <a href="progress.json">Avanzamento</a></p>',
          '<label>Anno: <select onchange="document.querySelectorAll(\'.case\').forEach(e=>e.style.display=(!this.value||e.dataset.year===this.value)?\'\':\'none\')"><option value="">Tutti</option>'+''.join(f'<option>{y}</option>' for y in sorted({r['year'] for r in visible}))+'</select></label><nav class="grid">']
    for r in visible:
        identity=html.escape(r['event_id']);text.append(f'<a class="case" data-year="{r["year"]}" href="#{identity}">{identity}<img loading="lazy" src="videos/{identity}.png"></a>')
    text.append('</nav>')
    for r in visible:
        identity=html.escape(r['event_id'])
        text.append(f'<article class="case" data-year="{r["year"]}" id="{identity}"><h2>{identity}</h2><p>{r["start"]} – {r["end"]} UTC · picco accordo {r["max_overlap_fraction"]:.1%} · {r["longest_overlap_run_frames"]} frame consecutivi sopra soglia</p><video controls preload="none" poster="videos/{identity}.png"><source src="videos/{identity}.mp4" type="video/mp4"></video><p><a href="videos/{identity}.png">Immagine completa</a> | <a href="videos/{identity}.mp4">MP4</a> | <a href="#">Indice</a></p></article>')
    text.append('</html>');(OUT/'index.html').write_text(''.join(text),encoding='utf-8')
    if audits:
        with (OUT/'event_selection.csv').open('w',encoding='utf-8',newline='') as f:
            w=csv.DictWriter(f,fieldnames=['event_id','accepted','longest_overlap_run_frames','max_overlap_fraction','max_radar_km2','max_largest_core45_km2']);w.writeheader()
            for a in audits:w.writerow({k:a[k] for k in ('event_id','accepted','longest_overlap_run_frames','max_overlap_fraction')}|dict(max_radar_km2=max(r['radar_km2'] for r in a['frames']),max_largest_core45_km2=max(r['largest_connected_ge45_with_core50_km2'] for r in a['frames'])))
        with (OUT/'frame_overlap.csv').open('w',encoding='utf-8',newline='') as f:
            fields=['event_id',*audits[0]['frames'][0].keys()];w=csv.DictWriter(f,fieldnames=fields);w.writeheader()
            for a in audits:
                for r in a['frames']:w.writerow(dict(event_id=a['event_id'],**r))
    return status

def self_test():
    q=np.array([.49,.5,np.nextafter(.5,1),.6,np.nan]);np.testing.assert_equal(np.isfinite(q)&(q>.5),[0,0,1,1,0])
    r=np.ones((10,10),bool);c=np.zeros_like(r);c[:2]=True;valid=r.copy()
    s=overlap_stats(r,c,valid,r);assert s['radar_overlap_fraction']==.2 and s['meets_overlap']
    s0=overlap_stats(np.zeros_like(r),c,valid,r);assert not s0['meets_overlap']
    valid[:1]=False;assert not overlap_stats(r,c,valid,r)['meets_overlap']
    assert decide([dict(time='2022-01-01T00:00',meets_overlap=True),dict(time='2022-01-01T00:15',meets_overlap=True)])[0]
    assert not decide([dict(time='2022-01-01T00:00',meets_overlap=True),dict(time='2022-01-01T00:30',meets_overlap=True)])[0]
    a=np.zeros((5,5));a[1:4,1:4]=1;lines=segments(np.arange(5),np.arange(5),a)
    d={};pack(d,'a',lines);assert all(np.array_equal(a,b) for a,b in zip(lines,unpack(d,'a')))
    print('strict QI, overlap denominator, common coverage, real cadence and contour serialization checks passed')

def main():
    p=argparse.ArgumentParser();p.add_argument('--audit',action='store_true');p.add_argument('--render',action='store_true');p.add_argument('--preview');p.add_argument('--self-test',action='store_true');p.add_argument('--workers',type=int,default=3);args=p.parse_args()
    if args.self_test:self_test();return
    OUT.mkdir(exist_ok=True);all_cases=cases();atomic(OUT/'cases.json',all_cases)
    protocol=dict(config=CONFIG,source_selection_sha256=sha(OLD/'selection_plan.json'),rdt_provenance=read(OLD/'render_protocol.json')['style'],implementation_sha256=sha(__file__))
    target=OUT/'protocol.json'
    if target.exists() and read(target)['config']!=CONFIG:raise RuntimeError('Changed numerical protocol')
    atomic(target,protocol)
    if args.preview:
        e=next(e for e in all_cases if e['event_id']==args.preview);print(json.dumps(render_case(e,preview=True)));return
    function=audit_case if args.audit else render_case if args.render else None
    if function is None:publish(all_cases,'indexed');return
    errors={};stage='auditing' if args.audit else 'rendering'
    with ProcessPoolExecutor(max_workers=args.workers,mp_context=multiprocessing.get_context('spawn')) as pool:
        jobs={pool.submit(function,e):e for e in all_cases}
        for task in as_completed(jobs):
            e=jobs[task]
            try:task.result()
            except Exception as exc:errors[e['event_id']]=repr(exc);print(json.dumps(dict(error=repr(exc),event_id=e['event_id'])),flush=True)
            state=publish(all_cases,stage,errors)
    state=publish(all_cases,('audited' if args.audit else 'complete') if not errors else 'failed',errors)
    print(json.dumps(state),flush=True)
    if errors:raise SystemExit(1)

if __name__=='__main__':main()
