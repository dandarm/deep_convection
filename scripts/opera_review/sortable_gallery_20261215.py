"""Presentation-only sortable, paginated gallery; numerical scan is unchanged."""
import json,os,time,sqlite3,csv,hashlib,argparse
from pathlib import Path
from datetime import datetime,timezone
import full_archive_rdt_worker_20261214 as w
import gallery_area_metrics_20261215 as gm
from archive_json_retry_20261215 import install
install()
ROOT=w.ROOT;OUT=ROOT/'render'

def atomic_text(path,text):
    path=Path(path);temp=path.with_name(path.name+f'.{os.getpid()}.{time.time_ns()}.part')
    temp.write_text(text,encoding='utf-8')
    for attempt in range(41):
        try:temp.replace(path);return
        except PermissionError:
            if attempt==40:raise
            time.sleep(.1)

def load_metrics():
    if not gm.DB.exists():return {}
    with sqlite3.connect('file:'+gm.DB.as_posix()+'?mode=ro',uri=True,timeout=10) as db:
        return {key:json.loads(record) for key,record in db.execute('select event_id,record from metrics')}

def publish(events,rejections,errors,stage,target='index.html',update_status=True):
    OUT.mkdir(exist_ok=True)
    if (ROOT/'selected_events.json').exists():events=w.read(ROOT/'selected_events.json')
    bytrack={e['track']:e for e in events}
    rows=[w.read(p) for p in (OUT/'videos').glob('*.json')];rows.sort(key=lambda r:(r['start'],r['event_id']))
    metrics=load_metrics();data=[];csvrows=[];ready=0
    for row in rows:
        identity=row['event_id'];e=bytrack.get(row['source_event']['full_archive_track'],{})
        stats=metrics.get(identity)
        if stats and stats['signature']!=gm.signature(row):stats=None
        ready+=bool(stats)
        data.append(dict(id=identity,year=row['year'],start=row['start'],end=row['end'],poster=f'videos/{identity}.png',video=f'videos/{identity}.mp4',
                         event_overlap=row['max_overlap_fraction'],overlap_frames=row['longest_overlap_run_frames'],
                         latitude=row['source_event']['latitude'],longitude=row['source_event']['longitude'],
                         strong=e.get('area200_duration45_verified',False),track_radar=e.get('max_radar_km2'),track_strong=e.get('max_strong_area45_km2'),
                         stats=stats['summary'] if stats else None,frames=stats['frames'] if stats else []))
        export=dict(event_id=identity,start_utc=row['start'],end_utc=row['end'],area200_duration45_verified=e.get('area200_duration45_verified',False),event_peak_overlap_fraction=row['max_overlap_fraction'])
        for field in gm.FIELDS:
            for aggregate in ('max','mean'):export[f'crop_{field}_{aggregate}']=stats['summary'][field][aggregate] if stats else None
        csvrows.append(export)
    status=w.read(ROOT/'progress.json') if (ROOT/'progress.json').exists() else {}
    summary=dict(videos=len(rows),metrics_ready=ready,selected_events=len(events),scan_percent=status.get('percent_rss'),updated_utc=datetime.now(timezone.utc).isoformat())
    payload=json.dumps(dict(items=data,summary=summary),ensure_ascii=False,separators=(',',':'),allow_nan=False).replace('<','\\u003c')
    page='''<!doctype html><html lang="it"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>OPERA–RDT: galleria ordinabile</title>
<style>body{font:17px system-ui;max-width:1450px;margin:25px auto;padding:0 20px;color:#142438;background:#fff}h1{font-size:1.75rem}a{color:#185b83}.controls{display:flex;flex-wrap:wrap;gap:14px;align-items:end;background:#f1f5f8;padding:16px;border:1px solid #d6e0e6;border-radius:8px;position:relative}label{display:flex;flex-direction:column;gap:5px;font-size:.9rem}select,button,input{font:inherit;padding:7px;border:1px solid #9aadb8;border-radius:4px;background:#fff;color:#142438}button{cursor:pointer}.check{flex-direction:row;align-items:center;padding:8px 0}.notice{padding:10px 0;color:#425c6c}.pager{display:flex;gap:12px;align-items:center;margin:15px 0;flex-wrap:wrap}.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(230px,1fr));gap:15px}.card{border:1px solid #d1dce3;padding:9px;text-decoration:none;border-radius:5px}.card img{width:100%;display:block}.card small{display:block;color:#385364;margin-top:5px}article{margin:35px 0;border-top:1px solid #ccd5df;padding-top:12px}article video{width:100%;background:#ddd}article h2{font-size:1.25rem}.metrics{display:flex;flex-wrap:wrap;gap:8px;margin:10px 0}.metric{background:#edf5f2;border-radius:4px;padding:7px 10px;font-size:.9rem}.event-note{color:#425c6c;font-size:.9rem}details{margin:15px 0}summary{cursor:pointer;font-weight:600}table{border-collapse:collapse;font-size:.9rem;max-width:100%;display:block;overflow:auto}td,th{padding:7px 10px;border-bottom:1px solid #d7dfe4;text-align:right}th:first-child,td:first-child{text-align:left}.muted{color:#687c88}button:disabled{opacity:.45;cursor:default}#empty{padding:30px;background:#f1f5f8}#items-status{min-height:1.5em}</style></head><body>
<h1>OPERA–RDT · galleria ordinabile</h1><p id="overall"></p>
<p><a href="../status.html">Monitor della scansione</a> · <a href="../event_catalog.csv">Catalogo degli eventi</a> · <a href="gallery_sort_metrics.csv">Metriche di ordinamento CSV</a> · <button id="reload">Aggiorna i nuovi video</button></p>
<div class="controls">
<label>Ordina per<select id="sort"><option value="date">Data e ora</option><option value="intersection_area">Intersezione radar ∩ RDT · km²</option><option value="overlap_ratio">Radar coperto da RDT nel crop · %</option><option value="iou">IoU radar / RDT nel crop · %</option><option value="radar_area">Area radar nel crop · km²</option><option value="rdt_area">Area RDT convettiva nel crop · km²</option><option value="union_area">Unione radar ∪ RDT nel crop · km²</option><option value="event_overlap">Accordo dell’oggetto evento · picco %</option><option value="track_radar">Area dell’oggetto radar · picco traccia km²</option><option value="track_strong">Eco ≥45 dBZ · picco traccia km²</option></select></label>
<label>Verso<select id="order"><option value="desc">Dal maggiore al minore</option><option value="asc">Dal minore al maggiore</option></select></label>
<label>Sintesi dei frame<select id="aggregate"><option value="max">Massimo</option><option value="mean">Media</option></select></label>
<label>Anno<select id="year"><option value="">Tutti</option></select></label>
<label>Video per pagina<select id="page-size"><option>12</option><option selected>24</option><option>48</option></select></label>
<label class="check"><input type="checkbox" id="strong">Solo eventi ≥200 km² per ≥45 minuti</label></div>
<p class="notice" id="metrics-status"></p><p id="items-status" aria-live="polite"></p>
<details><summary>Come leggere le aree e la sovrapposizione</summary><p>Le sei metriche del crop si riferiscono all’intero riquadro di 96×96 pixel SEVIRI mostrato nel video, non all’intera Europa né soltanto al singolo oggetto tracciato. RDT comprende sviluppo, maturità/decadimento e overshooting top; la nube blu non convettiva è esclusa.</p><p><b>Unione = radar + RDT − intersezione</b>. Sono incluse tutte le componenti disgiunte del crop; lo spazio fra loro non viene riempito. Intersezione, unione e rapporti sono calcolati in ogni frame e solo dopo se ne ricava massimo o media. I massimi di quantità diverse possono quindi riferirsi a istanti diversi.</p><p>Radar coperto da RDT = intersezione / radar. IoU = intersezione / unione. I rapporti con denominatore zero restano indefiniti e non entrano nella media dei rapporti. Le aree sono stimate con centri di pixel sulla stessa griglia OPERA da 2 km (4 km² per pixel), riportando RDT con il vicino più prossimo. Queste sono metriche geometriche dei segnali positivi visualizzati: copertura mancante o QI basso non diventano etichette negative.</p><p>La sintesi massimo/media vale per le sei metriche del crop. Gli ultimi tre ordinamenti riportano i riepiloghi originali dell’oggetto evento o della traccia, distinti dalle misure del crop. Il filtro dei 200 km² verifica eco ≥45 dBZ con nucleo ≥50 dBZ per 45 minuti lungo la traccia completa; tale massimo può trovarsi fuori dalla singola clip.</p><p>Visualizzazione invariata: QI strettamente &gt;0,5, nucleo 50/supporto 40 dBZ, contorno al livello 0,5 della maschera; RDT e radar a contorni opachi α=1 sopra e a destra; centro IR10.8 e dBZ EUMETNET; sinistra solo WV6.2−IR10.8, scala −10/+10 K. Candidati diagnostici RDT-CW-inspired, non convezione indipendentemente validata.</p></details>
<div class="pager"><button id="prev">← Precedenti</button><span id="page-label"></span><button id="next">Successivi →</button></div><nav id="cards" class="grid"></nav><p id="empty" hidden>Nessun video soddisfa i filtri scelti.</p><main id="articles"></main>
<div class="pager"><button id="prev-bottom">← Precedenti</button><span id="page-label-bottom"></span><button id="next-bottom">Successivi →</button></div>
<script type="application/json" id="gallery-data">'''+payload+'''</script><script src="gallery_sort.js"></script></body></html>'''
    atomic_text(OUT/target,page)
    js=(Path(__file__).parent/'sortable_gallery_20261215.js').read_text(encoding='utf-8')
    if not (OUT/'gallery_sort.js').exists() or (OUT/'gallery_sort.js').read_text(encoding='utf-8')!=js:atomic_text(OUT/'gallery_sort.js',js)
    if csvrows:
        temp=OUT/f'gallery_sort_metrics.{os.getpid()}.part.csv'
        with temp.open('w',encoding='utf-8',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=list(csvrows[0]));writer.writeheader();writer.writerows(csvrows)
        for attempt in range(30):
            try:temp.replace(OUT/'gallery_sort_metrics.csv');break
            except PermissionError:
                if attempt==29:raise
                time.sleep(.1)
    value=dict(stage=stage,videos_complete=len(rows),selected_events=len(events),closed_selected_events=sum(e.get('complete',False) for e in events),unrenderable=len(rejections),errors=errors,gallery_metrics_ready=ready)
    if update_status:
        w.atomic(ROOT/'render_progress.json',value);w.atomic(ROOT/'render_rejections.json',rejections)
        atomic_text(ROOT/'index.html','<!doctype html><meta charset="utf-8"><meta http-equiv="refresh" content="0;url=render/index.html"><a href="render/index.html">Apri la galleria ordinabile</a>')
    return value

def main():
    p=argparse.ArgumentParser();p.add_argument('--preview',action='store_true');args=p.parse_args()
    events=w.read(ROOT/'selected_events.json');rejected=w.read(ROOT/'render_rejections.json');progress=w.read(ROOT/'render_progress.json')
    print(json.dumps(publish(events,rejected,progress.get('errors',{}),progress['stage'],target='sorted_preview.html' if args.preview else 'index.html',update_status=not args.preview)))

if __name__=='__main__':main()
