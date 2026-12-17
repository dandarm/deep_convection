"""Run every frozen full-domain sequence and publish one live archive report."""
import os,sys,json,time,subprocess,argparse,html,sqlite3,csv
from pathlib import Path
import full_archive_rdt_worker_20261214 as w
ROOT=w.ROOT;BASE=w.BASE

def prepare():
    plan=w.read(ROOT/'plan.json')
    files=[Path(w.__file__),Path(__file__),BASE/'full_archive_renderer_20261214.py',BASE/'render_strict_qi_contours_overlap_20261214.py',BASE/'render_examples100.py',BASE/'render_opera_rdt_qi050_btd10.py',BASE/'prototype_opera_soft_mask.py',*sorted((w.m.REPO/'RDT_original/rdt_nwcsaf').glob('*.py'))]
    sources={str(p):w.sha(p) for p in files if p.exists()}
    protocol=dict(config=w.CONFIG,sources=sources,plan_sha256=w.sha(ROOT/'plan.json'),snapshot='2026-12-14',
                  no_country_or_candidate_selection=True,previous_100_cases_reused_as_archive_labels=False,
                  checkpoint='complete causal tracker + radar associations; checksum verified; two generations; journal replay after last checkpoint',
                  notes='The whole paired archive is scanned, including intermediate native 5-minute RSS slots. Native full-disk probe files are documented separately and are not concatenated with RSS.')
    p=ROOT/'protocol.json'
    if p.exists() and w.read(p)!=protocol:raise RuntimeError('Frozen protocol/source changed; use a new version or document recovery')
    w.atomic(p,protocol)
    for key in {s['grid_key'] for s in plan['sequences']}:
        g=dict(w.np.load(w.source.geometry_path(key)));w.mapping(key,g)
    return plan

def catalog(plan):
    events=[]
    for seq in plan['sequences']:
        p=w.sequence_dir(seq['id'])/'catalog.sqlite3'
        if not p.exists():continue
        try:
            with sqlite3.connect('file:'+p.as_posix()+'?mode=ro',uri=True,timeout=2) as db:
                events.extend(json.loads(r[0]) for r in db.execute('select record from events where eligible=1'))
        except sqlite3.OperationalError:continue
    events.sort(key=lambda e:(e['start'],e['track']))
    w.atomic(ROOT/'selected_events.json',events)
    fields=['track','sequence','start','end','complete','max_coincidence_run','max_overlap_fraction','max_radar_km2','max_strong_area45_km2','area200_duration45_verified','best_time','best_intersection_km2','cy','cx']
    temp=ROOT/'event_catalog.part.csv'
    with temp.open('w',encoding='utf-8',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore');writer.writeheader();writer.writerows(events)
    temp.replace(ROOT/'event_catalog.csv')
    return events

def publish(plan,stage,active,errors,started,events):
    states=[]
    for seq in plan['sequences']:
        p=w.sequence_dir(seq['id'])/'progress.json'
        if p.exists():states.append(w.read(p))
    processed=sum(s['processed'] for s in states);paired=sum(s['paired_processed'] for s in states)
    rates=[1/s['recent_seconds_per_rss_frame'] for s in states if s['sequence'] in active and s.get('recent_seconds_per_rss_frame')]
    remaining=plan['satellite_frames_to_process']-processed
    eta=remaining/sum(rates) if rates else None
    render=w.read(ROOT/'render_progress.json') if (ROOT/'render_progress.json').exists() else {}
    state=dict(stage=stage,total_rss_frames=plan['satellite_frames_to_process'],rss_processed=processed,
               total_radar_pairs=plan['paired_radar_frames'],radar_pairs_processed=paired,
               percent_rss=round(100*processed/plan['satellite_frames_to_process'],3),
               sequences_total=len(plan['sequences']),sequences_complete=sum(s['stage']=='complete' for s in states),
               active_sequences=sorted(active),invalid_observations_explicit=sum(s['invalid_frames'] for s in states),
               selected_events=len(events),closed_selected_events=sum(e.get('complete',False) for e in events),
               recent_estimated_scan_hours=round(eta/3600,2) if eta else None,
               eta_note='Recent active-worker rate; approximate, varies by scene and serial sequence tail',
               errors=errors,render=render,updated_utc=w.pd.Timestamp.now(tz='UTC').isoformat())
    w.atomic(ROOT/'progress.json',state)
    body=f'''<!doctype html><html lang="it"><meta charset="utf-8"><meta http-equiv="refresh" content="30"><title>Scansione completa OPERA–RDT</title><style>body{{font:18px system-ui;max-width:1100px;margin:35px auto;padding:0 20px}}pre{{white-space:pre-wrap}}</style><h1>Ricalcolo completo OPERA–SEVIRI–RDT</h1><p>Dominio comune europeo completo, tutti i periodi locali abbinati. QI &gt;0,5 esatto; nucleo 50/supporto 40 dBZ. Accordo radar–RDT ≥20% per due osservazioni radar consecutive dello stesso oggetto. Nessuna preselezione per paese, crop o vecchio evento.</p><p><b>{processed:,} / {plan['satellite_frames_to_process']:,} frame RSS</b> ({state['percent_rss']}%); <b>{paired:,} / {plan['paired_radar_frames']:,} confronti radar</b>. Eventi selezionati provvisori: {len(events)}.</p><p><a href="index.html">Galleria dei nuovi eventi</a> | <a href="event_catalog.csv">Catalogo CSV</a> | <a href="progress.json">Stato JSON</a> | <a href="protocol.json">Protocollo</a></p><p>I campi mancanti restano sconosciuti. I 200 km² per 45 minuti sono riportati come verifica separata: nessuna piccola coincidenza viene nascosta dal catalogo. I conteggi non rappresentano temporali indipendenti né convezione certificata. La pagina si aggiorna ogni 30 secondi.</p><pre>{html.escape(json.dumps(state,indent=2))}</pre></html>'''
    (ROOT/'status.html').write_text(body,encoding='utf-8')
    return state

def main():
    p=argparse.ArgumentParser();p.add_argument('--prepare',action='store_true');p.add_argument('--workers',type=int,default=3);args=p.parse_args()
    plan=prepare()
    if args.prepare:print(json.dumps({k:v for k,v in plan.items() if k!='sequences'}));return
    lock=w.acquire_file_lock(ROOT/'scan.lock')
    pending=sorted([s for s in plan['sequences'] if not (w.sequence_dir(s['id'])/'complete.json').exists()],key=lambda s:(-s['frames'],s['id']))
    active={};errors={};tick=time.monotonic();last_catalog=0.;events=catalog(plan);renderer=None
    creation=subprocess.CREATE_NO_WINDOW if os.name=='nt' else 0
    log=(ROOT/'scan.log').open('a',encoding='utf-8',buffering=1)
    def note(message):print(message,flush=True);log.write(w.pd.Timestamp.now(tz='UTC').isoformat()+' '+message+'\n')
    try:
        renderer_log=(ROOT/'renderer.log').open('a',encoding='utf-8')
        renderer=subprocess.Popen([sys.executable,'-u',str(BASE/'full_archive_renderer_20261214.py'),'--follow'],stdout=renderer_log,stderr=subprocess.STDOUT,creationflags=creation)
        w.atomic(ROOT/'renderer_launcher.json',dict(pid=renderer.pid,command=[sys.executable,str(BASE/'full_archive_renderer_20261214.py'),'--follow']))
        while pending or active:
            while pending and len(active)<args.workers:
                seq=pending.pop(0);directory=w.sequence_dir(seq['id']);directory.mkdir(parents=True,exist_ok=True)
                handle=(directory/'worker.log').open('a',encoding='utf-8')
                child=subprocess.Popen([sys.executable,'-u',str(BASE/'full_archive_rdt_worker_20261214.py'),'--sequence',str(seq['id'])],stdout=handle,stderr=subprocess.STDOUT,creationflags=creation)
                active[seq['id']]=(child,handle);note(f"sequence_started id={seq['id']} frames={seq['frames']} pid={child.pid}")
            for sid,(child,handle) in list(active.items()):
                code=child.poll()
                if code is not None:
                    handle.close();del active[sid]
                    if code:errors[str(sid)]=f'worker exit {code}; see sequences/{sid:04d}/worker.log'
                    note(f'sequence_finished id={sid} exit={code}')
            if time.monotonic()-last_catalog>=30:
                events=catalog(plan);last_catalog=time.monotonic()
            state=publish(plan,'scanning',active,errors,tick,events)
            if renderer.poll() is not None:
                note(f'renderer_stopped exit={renderer.returncode}');errors['renderer']=f'exit {renderer.returncode}; see renderer.log'
            time.sleep(10)
        events=catalog(plan)
        state=publish(plan,'scan_failed' if errors else 'scan_complete',active,errors,tick,events)
        note(json.dumps(state))
        if not errors:
            while renderer.poll() is None:
                state=publish(plan,'scan_complete',active,errors,tick,events);time.sleep(10)
            if renderer.returncode:errors['renderer']=f'exit {renderer.returncode}'
            state=publish(plan,'failed' if errors else 'complete',active,errors,tick,events);note(json.dumps(state))
    finally:log.close();lock.close()

if __name__=='__main__':main()
