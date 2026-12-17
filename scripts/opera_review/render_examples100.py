"""Render 90 additional qualified cases plus 10 preserved references."""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ.setdefault(key,'1')
import json,sqlite3,sys,time,hashlib,html,importlib.util,multiprocessing,subprocess,shutil
from pathlib import Path
from datetime import datetime
from concurrent.futures import ProcessPoolExecutor,wait,FIRST_COMPLETED
import numpy as np
import pandas as pd
import zarr
from pyproj import CRS,Transformer
BASE=Path(__file__).resolve().parent
OUT=BASE/'examples100_qi050_btd10_20261211'
spec=importlib.util.spec_from_file_location('style',BASE/'render_opera_rdt_qi050_btd10.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);m.OUT=OUT
try:
 from numcodecs import blosc
 blosc.set_nthreads(1)
 zarr.config.set({'async.concurrency':4,'threading.max_workers':2})
except (ImportError,AttributeError):pass
# Windows readers may briefly deny replacement of a progress file.
def robust_atomic(path,data):
 path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
 temp=path.with_name(path.name+f'.{os.getpid()}.{time.time_ns()}.part')
 temp.write_text(json.dumps(data,indent=2,ensure_ascii=False),encoding='utf-8')
 for attempt in range(60):
  try:temp.replace(path);return
  except PermissionError:
   if attempt==59:raise
   time.sleep(.02)
m.atomic=robust_atomic
NS5=300_000_000_000
FRAMES=None;STORES=None


def load_index():
 global FRAMES,STORES
 if FRAMES is not None:return
 with sqlite3.connect('file:'+(OUT/'inventory.sqlite3').as_posix()+'?mode=ro',uri=True) as db:
  FRAMES={int(t):(int(s),int(i),g) for t,s,i,g in db.execute('select time_ns,store_id,frame_idx,grid_key from frames')}
  STORES={int(i):p for i,p in db.execute('select id,path from stores')}


def geometry_path(key):return OUT/'geometries'/f'{key}.npz'


def ensure_geometry(key):
 path=geometry_path(key)
 if path.exists():return
 load_index()
 sid=next(v[0] for v in FRAMES.values() if v[2]==key);g=zarr.open_group(STORES[sid],mode='r')
 x=np.asarray(g['x'][:],float);y=np.asarray(g['y'][:],float);x=x if x[0]<x[-1] else x[::-1];y=y if y[0]>y[-1] else y[::-1]
 projection=str(g.attrs['projection_wkt']);old=m.geometry()
 path.parent.mkdir(exist_ok=True)
 if np.array_equal(x,old['x']) and np.array_equal(y,old['y']) and CRS.from_user_input(projection)==CRS.from_user_input(str(old['projection_wkt'])):
  # Reuse exact geodesic areas from the verified ten-case run.
  shutil.copyfile(m.CACHE_OUT/'geometry.npz',path);return
 print('Building native geometry:',key,len(y),len(x),flush=True)
 area=m.projected_pixel_areas(x,y,projection,allow_invalid=True).astype(np.float32)
 xx,yy=np.meshgrid(x,y);lon,lat=Transformer.from_crs(CRS.from_user_input(projection),4326,always_xy=True).transform(xx,yy)
 np.savez_compressed(path,x=x,y=y,area_km2=area,latitude=lat.astype(np.float32),longitude=lon.astype(np.float32),projection_wkt=np.array(projection))


class IndexedFrames:
 def __init__(self,g,key):self.g=g;self.key=key;self.stores={};self.block_key=None;self.block=None;load_index()
 def open(self,sid):
  if sid not in self.stores:
   data=zarr.open_group(STORES[sid],mode='r');x=np.asarray(data['x'][:],float);y=np.asarray(data['y'][:],float)
   flipx=x[0]>x[-1];flipy=y[0]<y[-1]
   if not np.array_equal(x[::-1] if flipx else x,self.g['x']) or not np.array_equal(y[::-1] if flipy else y,self.g['y']):raise ValueError('Changed native geometry')
   if [str(c) for c in data['channel'][:]]!=list(m.SEVIRI_7CH_NAMES):raise ValueError('Changed channels')
   if CRS.from_user_input(data.attrs['projection_wkt'])!=CRS.from_user_input(str(self.g['projection_wkt'])):raise ValueError('Changed CRS')
   if str(data.attrs.get('units'))!='K':raise ValueError('Require Kelvin')
   self.stores[sid]=(data,flipx,flipy)
  return self.stores[sid]
 def load(self,t):
  ns=pd.Timestamp(t).value
  if ns not in FRAMES:raise ValueError('Missing actual satellite timestamp')
  sid,index,key=FRAMES[ns]
  if key!=self.key:raise ValueError('Geometry changed within a sequence')
  data,flipx,flipy=self.open(sid)
  # Cache a small native time chunk to avoid decompressing adjacent frames twice.
  blocksize=min(int(data['seviri'].chunks[0]),4);start=(index//blocksize)*blocksize
  if self.block_key!=(sid,start):
   self.block=np.asarray(data['seviri'][start:min(start+blocksize,data['seviri'].shape[0]),:,:,:]);self.block_key=(sid,start)
  a=np.asarray(self.block[index-start],np.float32)
  if flipy:a=a[:,::-1,:]
  if flipx:a=a[:,:,::-1]
  a=np.ascontiguousarray(a)
  valid=np.isfinite(a).all(0)&(a>=100).all(0)&(a<=400).all(0)&np.isfinite(self.g['area_km2'])
  if valid.mean()<.5:raise ValueError('Missing or grossly invalid satellite observation')
  a[:,~valid]=np.nan
  return a,valid
 def close(self):self.stores.clear();self.block=None


def timeline(e):return list(pd.date_range(e['video_start'],e['video_end'],freq='15min').to_pydatetime())


def render_case(e,g,group,reader):
 movie=OUT/'videos'/(e['event_id']+'.mp4');meta=movie.with_suffix('.json')
 if movie.exists() and meta.exists():return json.loads(meta.read_text(encoding='utf-8'))
 movie.parent.mkdir(exist_ok=True);times=timeline(e);palette=m.eumetnet_palette();x,y=g['x'],g['y']
 crop,ce=m.old.event_crop(e,x,y,96,m.old.check_grid(x),m.old.check_grid(y));mapping=[m.old.indices_on_radar(x,y,2000),m.old.crop_radar_mapping(ce,2000)]
 def data(t):
  a,valid=reader.load(t)
  if not valid[crop].all():raise ValueError('Incomplete satellite crop')
  with np.load(OUT/'rdt'/group/f'{t:%Y%m%dT%H%M}.npz') as f:
   if str(f['time'])!=t.isoformat():raise ValueError('Label timestamp mismatch')
   rgba=m.rdt_rgba(f['semantic_label'],f['cell_id'],f['valid'])
  return a,rgba,m.radar_layers(t,mapping)
 tick=time.monotonic();a,rdt,echo=data(times[0]);fig,artists,crop,_,title=m.build_figure(g,e,a,rdt,echo,palette)
 temp=movie.with_suffix('.part.mp4')
 writer=m.CachedReviewWriter(fps=2,codec='libx264',extra_args=['-threads','1','-preset','fast','-crf','19','-pix_fmt','yuv420p','-movflags','+faststart'])
 try:
  anchor=datetime.fromisoformat(e['timestamp_utc']);poster_time=min(times,key=lambda t:abs(t-anchor));a,rdt,echo=data(poster_time)
  for artist,field in zip(artists,m.fields_for_frame(a,rdt,echo,crop,palette)):artist.set_data(field)
  title.set_text(f"{e['event_id']} | {poster_time:%Y-%m-%d %H:%M} UTC | QI >=0.5 | WV-IR +/-10 K")
  fig.savefig(movie.with_suffix('.png'),dpi=120)
  with writer.saving(fig,str(temp),dpi=120):
   for index,t in enumerate(times):
    a,rdt,echo=data(t)
    for artist,field in zip(artists,m.fields_for_frame(a,rdt,echo,crop,palette)):artist.set_data(field)
    title.set_text(f"{e['event_id']} | {t:%Y-%m-%d %H:%M} UTC | QI >=0.5 | WV-IR +/-10 K | {index+1}/{len(times)}")
    writer.grab_frame()
  temp.replace(movie)
 finally:m.plt.close(fig)
 check=subprocess.run(['ffmpeg','-v','error','-i',str(movie),'-f','null','-'],capture_output=True,text=True)
 if check.returncode or check.stderr.strip():raise RuntimeError('Decode failed: '+check.stderr[:300])
 row=dict(event_id=e['event_id'],year=e['timestamp_utc'][:4],video=str(movie),poster=str(movie.with_suffix('.png')),start=times[0].isoformat(),end=times[-1].isoformat(),frames=len(times),fps=2,full_decode_verified=True,is_reference=False,rdt_cache_group=group,rdt_source='RDT_original',radar_qi_threshold=.5,btd_display_limits_k=[-10,10],left_panel='radiometry only',crop_native_seviri_pixels=96,audit=e['audit'],render_s=round(time.monotonic()-tick,2),bytes=movie.stat().st_size)
 m.atomic(meta,row);print(json.dumps(dict(stage='video_ready',event_id=e['event_id'])),flush=True)
 return row


def process_group(group):
 key=group['grid_key'];g=dict(np.load(geometry_path(key)));directory=OUT/'rdt'/group['id'];directory.mkdir(parents=True,exist_ok=True)
 reader=IndexedFrames(g,key);needed={t for e in group['cases'] for t in timeline(e)};tick=time.monotonic()
 try:
  if not (directory/'complete.json').exists():
   tracker=m.NwcSafRdtTracker(m.CFG,separate_observation_support=True)
   times=list(pd.date_range(group['start'],group['end'],freq='5min').to_pydatetime())
   previous=None
   for i,t in enumerate(times):
    info=FRAMES[pd.Timestamp(t).value]
    if previous is not None and info[0]==previous[0] and info[1]!=previous[1]+1:raise ValueError('Reordered source indices')
    previous=info;a,valid=reader.load(t)
    result=tracker.step_frame(a,np.datetime64(t,'ns'),g['area_km2'],lat_deg=g['latitude'],lon_deg=g['longitude'],tropopause_temp_k=m.scene_reference(a))
    if t in needed:
     path=directory/f'{t:%Y%m%dT%H%M}.npz';temp=path.with_suffix('.part.npz')
     np.savez_compressed(temp,semantic_label=result['semantic_label'],cell_id=result['cell_id_map'],valid=result['valid_observation'],valid_history=result['valid_15m_target_mask'],time=np.array(t.isoformat()));temp.replace(path)
    m.atomic(directory/'progress.json',dict(stage='rdt',group=group['id'],completed=i+1,total=len(times),cases=len(group['cases']),last=t.isoformat(),elapsed_s=round(time.monotonic()-tick,1)))
   m.atomic(directory/'complete.json',dict(frames=len(times),saved_frames=len(needed),cases=len(group['cases']),source='RDT_original',elapsed_s=round(time.monotonic()-tick,1)))
  rows=[render_case(e,g,group['id'],reader) for e in group['cases']]
  return dict(group=group['id'],rows=rows)
 finally:reader.close()


def make_groups(cases):
 groups=[]
 for e in sorted(cases,key=lambda e:(e['grid_key'],e['rdt_start'])):
  start=pd.Timestamp(e['rdt_start']);end=pd.Timestamp(e['video_end'])
  if groups and groups[-1]['grid_key']==e['grid_key'] and start<=pd.Timestamp(groups[-1]['end']) and (max(end,pd.Timestamp(groups[-1]['end']))-pd.Timestamp(groups[-1]['start'])).total_seconds()<=240*60:
   groups[-1]['end']=max(end,pd.Timestamp(groups[-1]['end'])).isoformat();groups[-1]['cases'].append(e)
  else:groups.append(dict(grid_key=e['grid_key'],start=start.isoformat(),end=end.isoformat(),cases=[e]))
 for group in groups:
  group['id']='g_'+hashlib.sha256((group['grid_key']+group['start']+group['end']).encode()).hexdigest()[:12]
  group['frames']=int((pd.Timestamp(group['end'])-pd.Timestamp(group['start'])).total_seconds()/300)+1
 return groups


def all_ready(reference):
 result=list(reference)
 for p in (OUT/'videos').glob('*.json') if (OUT/'videos').exists() else []:
  row=json.loads(p.read_text(encoding='utf-8'))
  if Path(row['video']).exists():result.append(row)
 return sorted(result,key=lambda r:(r['year'],r['start'],r['event_id']))


def gallery(rows):
 def rel(path):return os.path.relpath(path,OUT).replace('\\','/')
 report=json.loads((OUT/'overlap_inventory.json').read_text(encoding='utf-8'))
 options=''.join(f'<option value="{year}">{year}</option>' for year in sorted({r['year'] for r in rows}))
 parts=['<!doctype html><html lang="it"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>100 esempi OPERA-SEVIRI-RDT</title><style>body{font:17px system-ui;max-width:1450px;margin:25px auto;padding:0 20px;color:#142438}video{width:100%;background:#ddd}a{color:#185b83}.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(230px,1fr));gap:15px}.grid img{width:100%}.grid a{border:1px solid #ccd5df;padding:8px;text-decoration:none}article{margin:35px 0;border-top:1px solid #ccd5df;padding-top:10px}summary{cursor:pointer}article img{max-width:100%}.reference{background:#f5f7fa}select{font:inherit;margin:10px;padding:5px}</style><h1>OPERA, SEVIRI e RDT: galleria ampliata</h1>',f'<p><b>{len(rows)} esempi pronti</b>. Ricerca su tutti gli anni con dati locali sovrapposti. Nuovi casi: almeno 200 km2 contigui di radar >=45 dBZ, nucleo >=50 dBZ, QI >=0.5 per almeno 45 minuti; sequenza SEVIRI reale e completa. I dieci esempi precedenti rimangono riferimenti di confronto, senza una nuova certificazione di area/durata. Sono clip candidate da esaminare, non temporali meteorologicamente indipendenti o verita convettiva validata.</p><p>Visualizzazione: WV6.2-IR10.8 da -10 a +10 K, bianco a zero, estremi saturi. Radar: nuclei 50 dBZ e supporto 40 dBZ, QI >=0.5. RDT_original GEN calcolato sul dominio completo con almeno 90 minuti di storia. A sinistra solo radiometria; al centro IR10.8 grigio e radar EUMETNET; a destra radiometria, RDT e radar verde. Coste, crop nativo 96x96. Radar opaco in alto, alpha massimo 0.85 a destra; RDT 0.62 sopra e 0.45 a destra. Nessuna interpolazione temporale.</p>',f'<p>Copertura locale: {report["paired_days"]} giornate con almeno una coppia, {report["paired_frames"]:,} timestamp comuni in {len(report["paired_calendar_years"])} anni calendario. <a href="overlap_by_year.csv">Copertura per anno CSV</a> | <a href="selection_plan.json">Selezione e criteri</a> | <a href="progress.json">Progresso</a></p><label>Anno: <select id="year" onchange="filterCases()"><option value="">Tutti</option>'+options+'</select></label><label>Tipo: <select id="kind" onchange="filterCases()"><option value="">Tutti</option><option value="new">Nuovi casi</option><option value="reference">Dieci riferimenti</option></select></label><nav class="grid">']
 for row in rows:
  kind='reference' if row['is_reference'] else 'new';poster=html.escape(rel(row['poster']))
  parts.append(f'<a class="case {kind}" data-year="{row["year"]}" data-kind="{kind}" href="#{row["event_id"]}">{row["event_id"]}<br>{row["start"][:16]}<img loading="lazy" src="{poster}"></a>')
 parts.append('</nav>')
 for row in rows:
  kind='reference' if row['is_reference'] else 'new';video=html.escape(rel(row['video']));poster=html.escape(rel(row['poster']))
  text='Riferimento precedente' if row['is_reference'] else f'Nuovo caso: area >=200 km2 per {row["audit"]["longest_min"]} minuti verificati'
  parts.append(f'<article class="case {kind}" data-year="{row["year"]}" data-kind="{kind}" id="{row["event_id"]}"><h2>{row["event_id"]}</h2><p>{row["start"]} - {row["end"]} UTC | {text}</p><video controls preload="none" poster="{poster}"><source src="{video}" type="video/mp4"></video><p><a href="{video}">Apri MP4</a> | <a href="{poster}">Apri immagine completa</a> | <a href="#">Indice</a></p><details><summary>Immagine statica</summary><img loading="lazy" src="{poster}"></details></article>')
 parts.append('<script>function filterCases(){const y=document.getElementById("year").value,k=document.getElementById("kind").value;document.querySelectorAll(".case").forEach(e=>e.style.display=(!y||e.dataset.year===y)&&(!k||e.dataset.kind===k)?"":"none")}</script></html>')
 (OUT/'index.html').write_text(''.join(parts),encoding='utf-8')


def main():
 selection=json.loads((OUT/'selection_plan.json').read_text(encoding='utf-8'));cases=selection['new_cases'];reference=[]
 for e in selection['reference_cases']:
  row=json.loads(Path(e['output']).with_suffix('.json').read_text(encoding='utf-8'));row.update(year=e['timestamp_utc'][:4],is_reference=True);reference.append(row)
 proto=m.scientific_protocol();previous=OUT/'render_protocol.json'
 metadata=dict(style=proto,render_source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),selection_sha256=hashlib.sha256((OUT/'selection_plan.json').read_bytes()).hexdigest(),rdt_context='At least 90 minutes; overlapping contexts share causal tracker state within bounded groups; native coordinate orientation and physical cell areas',native_missing_observations='explicit masks, no frame filling')
 if previous.exists() and json.loads(previous.read_text(encoding='utf-8'))!=metadata:raise RuntimeError('Render protocol changed')
 m.atomic(previous,metadata);m.eumetnet_palette()
 for key in sorted({e['grid_key'] for e in cases}):ensure_geometry(key)
 groups=make_groups(cases);m.atomic(OUT/'rdt_groups.json',groups);rows=all_ready(reference);gallery(rows)
 tick=time.monotonic();failures={};finished=set()
 with ProcessPoolExecutor(max_workers=5,mp_context=multiprocessing.get_context('spawn')) as executor:
  tasks={executor.submit(process_group,g):g for g in groups};pending=set(tasks)
  while pending:
   done,pending=wait(pending,timeout=20,return_when=FIRST_COMPLETED)
   for task in done:
    group=tasks[task]
    try:task.result();finished.add(group['id'])
    except Exception as e:failures[group['id']]=repr(e);print(json.dumps(dict(stage='error',group=group['id'],error=repr(e))),flush=True)
   rows=all_ready(reference);gallery(rows);progress=[]
   for group in groups:
    path=OUT/'rdt'/group['id']/'progress.json'
    if path.exists():progress.append(json.loads(path.read_text(encoding='utf-8')))
   state=dict(stage='running',total_examples=100,ready_examples=len(rows),new_ready=len(rows)-len(reference),groups_complete=len(finished),groups_total=len(groups),rdt_frames_complete=sum(r['completed'] for r in progress),rdt_frames_total=sum(g['frames'] for g in groups),errors=failures,elapsed_s=round(time.monotonic()-tick,1))
   m.atomic(OUT/'progress.json',state)
  state.update(stage='complete' if not failures and len(rows)>=100 else 'failed');m.atomic(OUT/'progress.json',state)
 print(json.dumps(state),flush=True)
 if state['stage']!='complete':raise SystemExit(1)
if __name__=='__main__':main()
