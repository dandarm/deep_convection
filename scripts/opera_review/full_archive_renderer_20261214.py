"""Incrementally render all complete, selected full-archive events as opaque contours."""
import os,sys,time,json,argparse,sqlite3,csv,subprocess,hashlib,html
from pathlib import Path
from datetime import datetime
import numpy as np
import pandas as pd
from pyproj import Transformer
import full_archive_rdt_worker_20261214 as w
import render_strict_qi_contours_overlap_20261214 as style

ROOT=w.ROOT;OUT=ROOT/'render'
style.OUT=OUT;style.m.OUT=OUT
style.source.OUT=ROOT/'inventory'
style.source.IndexedFrames=w.SnapshotReader

def get_window(event,seq,paired):
    best=pd.Timestamp(event['best_time']);lo=seq['times_ns'][0];hi=seq['times_ns'][-1]
    starts=[best-pd.Timedelta(minutes=15*k) for k in (2,1,3,0,4,5)]
    for start in starts:
        end=start+pd.Timedelta(minutes=75)
        if start.value<lo or end.value>hi:continue
        times=pd.date_range(start,end,freq='15min')
        if all(t.value in paired for t in times):return start,end,times
    return None

def prepare_clip(event,seq,paired):
    win=get_window(event,seq,paired)
    if win is None:return dict(rejected='no complete 75-minute radar/RSS window containing a qualifying pair')
    start,end,times=win
    directory=w.sequence_dir(seq['id']);canonical=[directory/'frames'/f'{t:%Y%m%dT%H%M}.npz' for t in times]
    if not all(p.exists() for p in canonical):
        if (directory/'complete.json').exists():return dict(rejected='paired frame not committed in completed sequence')
        return None
    lon,lat=Transformer.from_crs(w.m.old.OPERA_CRS,4326,always_xy=True).transform((event['cx']+.5)*2000,-(event['cy']+.5)*2000)
    e=dict(event_id='opera_rdt_'+event['track'],timestamp_utc=event['best_time'],video_start=start.isoformat(),video_end=end.isoformat(),longitude=float(lon),latitude=float(lat),grid_key=seq['grid_key'],is_reference=False,full_archive_sequence=seq['id'],full_archive_track=event['track'])
    g=dict(np.load(w.source.geometry_path(seq['grid_key'])))
    crop,extent=style.m.old.event_crop(e,g['x'],g['y'],96,style.m.old.check_grid(g['x']),style.m.old.check_grid(g['y']))
    mapinside,rr,cc=style.m.old.crop_radar_mapping(extent,2000)
    rx=(np.arange(1900)+.5)*2000;ry=-(np.arange(2200)+.5)*2000
    transform=Transformer.from_crs(style.m.old.OPERA_CRS,style.m.old.RSS_CRS,always_xy=True)
    with sqlite3.connect('file:'+(directory/'catalog.sqlite3').as_posix()+'?mode=ro',uri=True) as db:
        objects={t:json.loads(r) for t,r in db.execute('select time,record from objects where track=? and time>=? and time<=?',(event['track'],start.isoformat(),end.isoformat()))}
        frame_meta={t:json.loads(r) for t,r in db.execute('select time,record from frames where paired=1 and time>=? and time<=?',(start.isoformat(),end.isoformat()))}
    rows=[]
    for t,p in zip(times,canonical):
        key=t.to_pydatetime().isoformat();obj=objects.get(key,{})
        rows.append(dict(time=key,meets_overlap=bool(obj.get('coincidence',False)),radar_overlap_fraction=obj.get('overlap_fraction',0.),intersection_km2=obj.get('intersection_km2',0),radar_km2=obj.get('radar_km2',0)))
        target=style.paths(e,t)
        if target.exists():continue
        with np.load(p) as f:
            if str(f['time'])!=key:raise ValueError('Canonical frame timestamp mismatch')
            labels=f['semantic_label'];valid=f['valid'].astype(bool);selected=np.unpackbits(f['radar_mask_packed'],count=2200*1900).reshape(2200,1900).astype(bool)
        grouped=style.m.NATIVE_TO_FIVE[np.where(valid,labels,0)];data={}
        for k in range(1,5):style.pack(data,f'rdt{k}',style.segments(g['x'],g['y'],grouped==k,valid))
        style.pack(data,'radar',style.reproject_lines(style.segments(rx,ry,selected),transform))
        info=frame_meta[key]['radar'];path=Path(info['path'])
        zm,qm,zc,qc=style.m.radar_io.metadata(str(path))
        if hashlib.sha256(style.m.radar_io.payload(str(path))).hexdigest()!=info['sha256']:raise ValueError('Canonical radar input changed')
        z=style.m.radar_io.read_region(str(path),'dataset1/data1/data',(0,2200,0,1900),zc)*zm['gain']+zm['offset']
        q=style.m.radar_io.read_region(str(path),'dataset2/data1/data',(0,2200,0,1900),qc)*qm['gain']+qm['offset']
        assert np.all(q[selected]>.5)
        image=np.full(mapinside.shape,np.nan,np.float32);image[mapinside]=np.where(selected[rr,cc],z[rr,cc],np.nan)
        data.update(radar_crop_z=image,time=np.array(key));target.parent.mkdir(parents=True,exist_ok=True)
        temp=target.with_suffix('.part.npz');np.savez_compressed(temp,**data);temp.replace(target)
        style.m.radar_io.chunk.cache_clear();style.m.radar_io.payload.cache_clear()
    accepted,best=style.decide(rows)
    if not accepted:return dict(rejected='75-minute clip does not contain two qualifying consecutive object observations')
    w.atomic(style.metric_path(e),dict(event_id=e['event_id'],accepted=True,longest_overlap_run_frames=best,max_overlap_fraction=max(r['radar_overlap_fraction'] for r in rows),frames=rows,full_archive_event=event,config=w.CONFIG))
    return dict(case=e)

def publish(events,rejections,errors,stage):
    rows=[w.read(p) for p in (OUT/'videos').glob('*.json')] if (OUT/'videos').exists() else []
    heading=f'''<h1>Eventi OPERA–RDT dall’intero archivio</h1><p><b>{len(rows)} video disponibili</b> · {len(events)} coincidenze persistenti individuate finora. Ricerca sul dominio comune europeo completo e su tutti i 37.193 abbinamenti locali; ricalcolo RDT in corso sui 110.002 passi RSS reali, senza preselezione dei vecchi 100 eventi. I conteggi sono provvisori: lo stato completo è indicato nel monitor.</p><p>Ogni oggetto radar è valutato individualmente sulla griglia nativa da 2 km. Almeno il 20% della sua area osservabile deve intersecare classi convettive RDT in almeno due frame radar consecutivi dello stesso oggetto. Occorre copertura RDT valida ≥95%; la nube fredda non convettiva blu non conta come accordo convettivo. Il catalogo riporta separatamente area ≥200 km² per ≥45 minuti.</p><p>WV6.2−IR10.8: −10/+10 K, bianco a zero. QI &gt;0,5 esatto. Contorni RDT nei colori originali e radar verde, tutti alpha 1 in alto e a destra; a sinistra solo radiometria; al centro IR10.8 e dBZ opachi con palette EUMETNET. Nucleo radar 50/supporto 40 dBZ; contorno al livello 0,5 della stessa maschera. Nessun riempimento di frame mancanti; le clip incomplete o con crop non valido sono segnalate e non riparate.</p><p><a href="../status.html">Monitor della scansione completa</a> | <a href="../event_catalog.csv">Tutti gli eventi selezionati</a> | <a href="../render_rejections.json">Eventi non visualizzabili e motivi</a> | <a href="../protocol.json">Protocollo</a></p>'''
    page=['<!doctype html><html lang="it"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>OPERA–RDT: archivio completo</title><style>body{font:17px system-ui;max-width:1450px;margin:25px auto;padding:0 20px;color:#142438}video,article img{width:100%}.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(230px,1fr));gap:15px}.grid img{width:100%}article{margin:35px 0;border-top:1px solid #ccc;padding-top:10px}a{color:#185b83}</style>',heading]
    page.append('<label>Anno: <select onchange="document.querySelectorAll(\'.case\').forEach(e=>e.style.display=(!this.value||e.dataset.year===this.value)?\'\':\'none\')"><option value="">Tutti</option>'+''.join(f'<option>{y}</option>' for y in sorted({r['year'] for r in rows}))+'</select></label><nav class="grid">')
    for r in sorted(rows,key=lambda r:r['start']):
        identity=html.escape(r['event_id']);page.append(f'<a class="case" data-year="{r["year"]}" href="#{identity}">{identity}<img loading="lazy" src="videos/{identity}.png"></a>')
    page.append('</nav>')
    for r in sorted(rows,key=lambda r:r['start']):
        identity=html.escape(r['event_id']);page.append(f'<article class="case" data-year="{r["year"]}" id="{identity}"><h2>{identity}</h2><p>{r["start"]} – {r["end"]} UTC · picco accordo {r["max_overlap_fraction"]:.1%} · {r["longest_overlap_run_frames"]} frame consecutivi sopra soglia</p><video controls preload="none" poster="videos/{identity}.png"><source src="videos/{identity}.mp4" type="video/mp4"></video><p><a href="videos/{identity}.png">Immagine completa</a> | <a href="videos/{identity}.mp4">MP4</a> | <a href="#">Indice</a></p></article>')
    page.append('</html>');(OUT/'index.html').write_text(''.join(page),encoding='utf-8')
    (ROOT/'index.html').write_text('<!doctype html><meta charset="utf-8"><meta http-equiv="refresh" content="0;url=render/index.html"><a href="render/index.html">Apri la galleria degli eventi</a>',encoding='utf-8')
    value=dict(stage=stage,videos_complete=len(rows),selected_events=len(events),closed_selected_events=sum(e.get('complete',False) for e in events),unrenderable=len(rejections),errors=errors)
    w.atomic(ROOT/'render_progress.json',value);w.atomic(ROOT/'render_rejections.json',rejections)
    return value

def main():
    p=argparse.ArgumentParser();p.add_argument('--follow',action='store_true');args=p.parse_args()
    OUT.mkdir(exist_ok=True);lock=w.acquire_file_lock(ROOT/'renderer.lock');w.source.load_index()
    plan=w.read(ROOT/'plan.json');seqs={s['id']:s for s in plan['sequences']}
    with sqlite3.connect(ROOT/'inventory/inventory.sqlite3') as db:paired={int(t) for t, in db.execute('select time_ns from paired')}
    rejected=w.read(ROOT/'render_rejections.json') if (ROOT/'render_rejections.json').exists() else {};errors={}
    try:
        while True:
            events=w.read(ROOT/'selected_events.json') if (ROOT/'selected_events.json').exists() else []
            finished={p.stem.removeprefix('opera_rdt_') for p in (OUT/'videos').glob('*.json')} if (OUT/'videos').exists() else set()
            pending=[e for e in events if e.get('complete') and e['track'] not in finished and e['track'] not in rejected and e['track'] not in errors]
            for event in sorted(pending,key=lambda e:(-e['best_intersection_km2'],e['track'])):
                try:
                    result=prepare_clip(event,seqs[event['sequence']],paired)
                    if result is None:continue
                    if 'rejected' in result:rejected[event['track']]=result['rejected'];continue
                    style.render_case(result['case']);print(json.dumps(dict(video_ready=event['track'])),flush=True)
                except ValueError as exc:
                    if str(exc) in ('Incomplete satellite crop','Invalid native satellite crop','Missing or grossly invalid satellite observation','Event centre is outside the SEVIRI grid'):
                        rejected[event['track']]=str(exc)
                    else:errors[event['track']]=repr(exc)
                except Exception as exc:errors[event['track']]=repr(exc)
                publish(events,rejected,errors,'rendering')
            state=w.read(ROOT/'progress.json') if (ROOT/'progress.json').exists() else {}
            done=state.get('stage') in ('scan_complete','complete','scan_failed','failed')
            publish(events,rejected,errors,'complete' if done else 'following_scan')
            if done or not args.follow:break
            time.sleep(20)
    finally:lock.close()
    if errors:raise SystemExit(1)

if __name__=='__main__':main()
