"""Ten separate visual trials; reuse canonical full-domain science unchanged."""
import os
for name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ.setdefault(name,'1')
import argparse,hashlib,html,json,sqlite3,subprocess,time
from pathlib import Path
import numpy as np
import pandas as pd
import cartopy.crs as ccrs
from matplotlib.colors import Normalize
from matplotlib.cm import ScalarMappable
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib.path import Path as MplPath
import full_archive_renderer_20261214 as archive
from archive_json_retry_20261215 import install,read_retry
install()
w=archive.w; style=archive.style; m=style.m; old=m.old
ROOT=w.ROOT
OUT=ROOT/'multispectral_trial10_20261215'
BOUNDS=(-20.,40.,30.,60.)
FIELDS=[
    ('WV 6.2 − IR 10.8',-10,10,[-10,0,10],'K','Contrasto WV / sommità'),
    ('IR 10.8',190,300,[200,250,300],'K','Temperatura di brillanza'),
    ('WV 6.2 − WV 7.3',-20,5,[-20,-10,0,5],'K','Contrasto fra bande WV'),
    ('IR 10.8 − IR 12.0',-5,10,[-5,0,5,10],'K','Split window / opacità'),
    ('IR 10.8 − IR 8.7',-5,10,[-5,0,5,10],'K','Fase / microfisica'),
    ('IR 13.4 − IR 10.8',-30,10,[-30,-15,0,10],'K','Assorbimento CO₂'),
]
CONFIG=dict(domain_lonlat=list(BOUNDS),crop_pixels=96,fields=FIELDS,
            raw_radar='all decoded finite DBZH samples except ODIM nodata/undetect; no QI or dBZ gate',
            missing='explicit grey hatching; undetect retains IR108 background',
            overlays='canonical unchanged QI>0.5 core50/support40 contours and RDT_original contours, alpha=1',
            output_cadence_minutes=15,output_frames=6,fps=2,temporal_filling=False)

def spectral(a):
    return [a[0]-a[4],a[4],a[0]-a[1],a[4]-a[5],a[4]-a[2],a[6]-a[4]]

def in_domain(lon,lat):
    return np.isfinite(lon)&np.isfinite(lat)&(lon>=BOUNDS[0])&(lon<=BOUNDS[1])&(lat>=BOUNDS[2])&(lat<=BOUNDS[3])

def raw_decode(raw,meta):
    detected=np.isfinite(raw)&(raw!=meta['nodata'])&(raw!=meta['undetect'])
    decoded=raw.astype(np.float32)*meta['gain']+meta['offset']
    detected &= np.isfinite(decoded)
    return np.where(detected,decoded,np.nan), raw==meta['nodata'], raw==meta['undetect']

def choose():
    target=OUT/'selection.json'
    if target.exists():return read_retry(target)['videos']
    with sqlite3.connect('file:'+(ROOT/'gallery_area_metrics.sqlite3').as_posix()+'?mode=ro',uri=True) as db:
        metrics={k:json.loads(r) for k,r in db.execute('select event_id,record from metrics')}
    eligible=[];geometries={}
    for p in (ROOT/'render/videos').glob('*.json'):
        v=read_retry(p);e=v['source_event'];metric=metrics.get(v['event_id'])
        if not metric or not in_domain(e['longitude'],e['latitude']):continue
        if e['grid_key'] not in geometries:geometries[e['grid_key']]=dict(np.load(w.source.geometry_path(e['grid_key'])))
        g=geometries[e['grid_key']]
        crop,_=old.event_crop(e,g['x'],g['y'],96,old.check_grid(g['x']),old.check_grid(g['y']))
        # All six small radiometric views must lie within the requested domain too.
        if not in_domain(g['longitude'][crop],g['latitude'][crop]).all():continue
        v['crop_metrics']=metric['summary'];eligible.append(v)
    eligible.sort(key=lambda v:(-v['crop_metrics']['intersection_area']['max'],v['event_id']))
    chosen=[]
    # Prefer broad overlap, but do not show ten adjacent crops of one storm.
    for v in eligible:
        e=v['source_event'];t=pd.Timestamp(v['start'])
        if any(abs((t-pd.Timestamp(c['start'])).total_seconds())<12*3600 and
               np.hypot((e['longitude']-c['source_event']['longitude'])*np.cos(np.deg2rad(e['latitude'])),
                        e['latitude']-c['source_event']['latitude'])*111<650 for c in chosen):continue
        chosen.append(v)
        if len(chosen)==10:break
    if len(chosen)!=10:raise ValueError(f'Only {len(chosen)} distinct available cases')
    w.atomic(target,dict(videos=chosen,eligible_videos=len(eligible),
                        rule='largest crop intersection first, suppress same-system views within 12h and 650km; entire crop within requested domain',
                        scope='ten diagnostic views, not representative climatological sampling'))
    return chosen

def boundary():
    lon0,lon1,lat0,lat1=BOUNDS;n=129
    lon=np.r_[np.linspace(lon0,lon1,n),np.full(n,lon1),np.linspace(lon1,lon0,n),np.full(n,lon0),lon0]
    lat=np.r_[np.full(n,lat0),np.linspace(lat0,lat1,n),np.full(n,lat1),np.linspace(lat1,lat0,n),lat0]
    xy=old.RSS_MAP.transform_points(ccrs.PlateCarree(),lon,lat)[:,:2]
    if not np.isfinite(xy).all():raise ValueError('Nonfinite display-domain boundary')
    return MplPath(xy)

def figure(g,e,a,data,palette,radar,missing):
    fig=m.plt.figure(figsize=(18,12.5),dpi=120,facecolor='white')
    extent=(g['x'][0]-old.check_grid(g['x']),g['x'][-1]+old.check_grid(g['x']),
            g['y'][-1]-old.check_grid(g['y']),g['y'][0]+old.check_grid(g['y']))
    crop,ce=old.event_crop(e,g['x'],g['y'],96,old.check_grid(g['x']),old.check_grid(g['y']))
    top=fig.add_axes([.025,.515,.465,.405],projection=old.RSS_MAP)
    domain=in_domain(g['longitude'],g['latitude'])
    main=old.layer(top,np.where(domain,a[0]-a[4],np.nan),extent,old.BTD_COLORS,old.BTD_SCALE)
    top.set_extent(BOUNDS,crs=ccrs.PlateCarree());top.set_boundary(boundary(),transform=old.RSS_MAP)
    top.coastlines(resolution='50m',color='#202936',linewidth=.55,zorder=3)
    grid=top.gridlines(crs=ccrs.PlateCarree(),draw_labels=True,xlocs=[-20,0,20,40],ylocs=[30,40,50,60],linewidth=.35,color='#555',alpha=.5)
    grid.top_labels=False;grid.right_labels=False;grid.xlabel_style={'size':8};grid.ylabel_style={'size':8}
    top.set_title('20°W–40°E · 30–60°N | WV−IR + contorni RDT e radar',fontsize=11,pad=10)
    x0,x1,y0,y1=ce
    for color,lw in (('#15202d',2.8),('white',1.2)):
        top.add_patch(Rectangle((x0,y0),x1-x0,y1-y0,fill=False,edgecolor=color,linewidth=lw,transform=old.RSS_MAP,zorder=7))
    spectral_images=[]
    fields=spectral(a)
    for i,(name,lo,hi,ticks,unit,hint) in enumerate(FIELDS):
        row,col=divmod(i,3);left=.535+col*.153;bottom=.741-row*.232
        ax=fig.add_axes([left,bottom,.135,.164],projection=old.RSS_MAP)
        cmap='gray_r' if i==1 else old.BTD_COLORS
        # TwoSlopeNorm preserves white at zero for every BTD with asymmetric limits.
        norm=Normalize(lo,hi,clip=True) if i==1 else old.TwoSlopeNorm(vmin=lo,vcenter=0,vmax=hi)
        spectral_images.append(old.layer(ax,fields[i][crop],ce,cmap,norm))
        old.map_context(ax,ce,borders=False);ax.set_title(name,fontsize=9,pad=5)
        bar=fig.colorbar(ScalarMappable(norm=norm,cmap=cmap),cax=fig.add_axes([left,bottom-.019,.135,.008]),orientation='horizontal',ticks=ticks,extend='both')
        bar.ax.tick_params(labelsize=7,pad=1);bar.set_label(unit+' · '+hint,fontsize=7,labelpad=2)
    left=fig.add_axes([.035,.10,.44,.335],projection=old.RSS_MAP)
    right=fig.add_axes([.535,.10,.44,.335],projection=old.RSS_MAP)
    ir=old.layer(left,a[4][crop],ce,'gray_r',old.IR_SCALE)
    raw=left.imshow(style.radar_rgba(radar,palette),extent=ce,origin='upper',transform=old.RSS_MAP,interpolation='nearest',zorder=2)
    unknown=left.imshow(unknown_rgba(missing),extent=ce,origin='upper',transform=old.RSS_MAP,interpolation='nearest',zorder=2.2)
    overlay=old.layer(right,fields[0][crop],ce,old.BTD_COLORS,old.BTD_SCALE)
    outlines=[]
    for ax,lw in ((top,.65),(right,1.15)):
        for k in range(1,5):
            artist=LineCollection(style.unpack(data,f'rdt{k}'),colors=[m.RDT_PALETTE[k]],linewidths=lw,alpha=1,zorder=4,transform=old.RSS_MAP)
            ax.add_collection(artist);outlines.append((artist,f'rdt{k}'))
        artist=LineCollection(style.unpack(data,'radar'),colors=[style.RADAR_COLOR],linewidths=lw+.2,alpha=1,zorder=5,transform=old.RSS_MAP)
        ax.add_collection(artist);outlines.append((artist,'radar'))
    for ax in (left,right):old.map_context(ax,ce,borders=False)
    left.set_title('IR 10.8 + tutti gli echi OPERA · nessun filtro QI o dBZ',fontsize=11,pad=8)
    right.set_title('WV 6.2 − IR 10.8 + contorni RDT e radar filtrato',fontsize=11,pad=8)
    bar=fig.colorbar(ScalarMappable(norm=palette[1],cmap=palette[0]),cax=fig.add_axes([.075,.066,.36,.011]),orientation='horizontal',ticks=[-6,0,12,24,34,40,45,50],extend='both')
    bar.ax.tick_params(labelsize=8);bar.set_label('OPERA DBZH [dBZ] · palette EUMETNET · valori estremi saturati',fontsize=9)
    bar=fig.colorbar(ScalarMappable(norm=old.BTD_SCALE,cmap=old.BTD_COLORS),cax=fig.add_axes([.575,.066,.36,.011]),orientation='horizontal',ticks=[-10,-5,0,5,10],extend='both')
    bar.ax.tick_params(labelsize=8);bar.set_label('WV 6.2 − IR 10.8 [K] · bianco a zero',fontsize=9)
    handles=[Line2D([0],[0],color=m.RDT_PALETTE[k],lw=2,label=m.RDT_NAMES[k]) for k in range(1,5)]
    handles.append(Line2D([0],[0],color=style.RADAR_COLOR,lw=2,label='Radar: QI >0,5 · nucleo 50 / supporto 40 dBZ'))
    fig.legend(handles=handles,loc='lower center',bbox_to_anchor=(.5,.018),ncol=5,fontsize=8,frameon=False)
    fig.text(.5,.004,'Crop nativo 96×96 SEVIRI · tutti i contorni α=1 · tratteggio grigio: radar mancante/fuori copertura · sotto rilevabilità: fondo IR',ha='center',fontsize=8)
    title=fig.suptitle('',y=.981,fontsize=12)
    return fig,dict(main=main,spectral=spectral_images,ir=ir,raw=raw,unknown=unknown,overlay=overlay),outlines,crop,domain,title

def unknown_rgba(mask):
    r,c=np.indices(mask.shape);stripe=((r+c)%14)<3
    a=np.zeros((*mask.shape,4),np.float32);a[...,:3]=.4
    a[...,3]=np.where(mask,np.where(stripe,.7,.13),0)
    return a

def raw_frame(v,t,mapping,expected):
    path=Path(expected['path'])
    if hashlib.sha256(m.radar_io.payload(str(path))).hexdigest()!=expected['sha256']:raise ValueError('Canonical radar source changed')
    zm,qm,zc,qc=m.radar_io.metadata(str(path))
    raw=m.radar_io.read_region(str(path),'dataset1/data1/data',(0,2200,0,1900),zc)
    z,nodata,undetect=raw_decode(raw,zm)
    inside,rr,cc=mapping
    result=np.full(inside.shape,np.nan,np.float32);result[inside]=z[rr,cc]
    missing=~inside.copy();missing[inside]=nodata[rr,cc]
    qr=m.radar_io.read_region(str(path),'dataset2/data1/data',(0,2200,0,1900),qc)
    q=qr*qm['gain']+qm['offset'];detected=np.isfinite(z[rr,cc])
    stats=dict(time=t.isoformat(),radar_path=str(path),radar_sha256=expected['sha256'],
               displayed_samples=int(np.isfinite(result).sum()),missing_display_samples=int(missing.sum()),
               undetect_display_samples=int(undetect[rr,cc].sum()),
               samples_at_qi_le050=int((detected&(q[rr,cc]<=.5)).sum()),
               samples_dbz_lt40=int((detected&(z[rr,cc]<40)).sum()),
               min_dbz=float(np.nanmin(result)) if np.isfinite(result).any() else None,
               max_dbz=float(np.nanmax(result)) if np.isfinite(result).any() else None)
    m.radar_io.chunk.cache_clear();m.radar_io.payload.cache_clear()
    return result,missing,stats

def render(v,preview=False):
    e=v['source_event'];movie=OUT/'videos'/f"{v['event_id']}.mp4";meta=movie.with_suffix('.json')
    if meta.exists() and not preview:return read_retry(meta)
    g=dict(np.load(w.source.geometry_path(e['grid_key'])))
    crop,ce=old.event_crop(e,g['x'],g['y'],96,old.check_grid(g['x']),old.check_grid(g['y']))
    mapping=old.crop_radar_mapping(ce,2000)
    reader=w.SnapshotReader(g,e['grid_key']);palette=m.eumetnet_palette();times=w.source.timeline(e)
    with sqlite3.connect('file:'+(w.sequence_dir(e['full_archive_sequence'])/'catalog.sqlite3').as_posix()+'?mode=ro',uri=True) as db:
        radar={t:json.loads(r)['radar'] for t,r in db.execute('select time,record from frames where paired=1 and time>=? and time<=?',(v['start'],v['end']))}
    def load(t):
        a,valid=reader.load(t)
        if not valid[crop].all():raise ValueError('Incomplete satellite crop')
        data=style.frame(e,t)
        if str(data['time'])!=t.isoformat():raise ValueError('Contour timestamp mismatch')
        z,missing,stats=raw_frame(v,t,mapping,radar[t.isoformat()])
        return a,data,z,missing,stats
    tick=time.monotonic();poster_t=pd.Timestamp(v['poster_time']).to_pydatetime()
    a,data,z,missing,_=load(poster_t)
    fig,images,outlines,crop,domain,title=figure(g,e,a,data,palette,z,missing);stats=[]
    def update(t):
        a,data,z,missing,row=load(t);fields=spectral(a)
        images['main'].set_data(np.where(domain,fields[0],np.nan))
        for im,field in zip(images['spectral'],fields):im.set_data(field[crop])
        images['ir'].set_data(a[4][crop]);images['raw'].set_data(style.radar_rgba(z,palette))
        images['unknown'].set_data(unknown_rgba(missing));images['overlay'].set_data(fields[0][crop])
        for artist,name in outlines:artist.set_segments(style.unpack(data,name))
        title.set_text(f"{v['event_id']} | {t:%Y-%m-%d %H:%M} UTC | prova multispettrale")
        return row
    try:
        update(poster_t);fig.savefig(movie.with_suffix('.preview.png' if preview else '.png'),dpi=120)
        if preview:return dict(poster=str(movie.with_suffix('.preview.png')))
        writer=style.ContourWriter(fps=2,codec='libx264',extra_args=['-threads','1','-preset','fast','-crf','19','-pix_fmt','yuv420p','-movflags','+faststart'])
        temp=movie.with_suffix('.part.mp4')
        with writer.saving(fig,str(temp),dpi=120):
            for t in times:stats.append(update(t));writer.grab_frame()
        temp.replace(movie)
    finally:m.plt.close(fig);reader.close()
    check=subprocess.run(['ffmpeg','-v','error','-i',str(movie),'-f','null','-'],capture_output=True,text=True)
    if check.returncode or check.stderr.strip():raise RuntimeError('Full video decode failed: '+check.stderr[:200])
    result=dict(event_id=v['event_id'],video=str(movie),poster=str(movie.with_suffix('.png')),source_video=v,
                frames=stats,frame_count=len(stats),fps=2,full_decode_verified=True,
                render_seconds=round(time.monotonic()-tick,2),config=CONFIG)
    w.atomic(meta,result);print(json.dumps(dict(video_ready=v['event_id'],seconds=result['render_seconds'])),flush=True)
    return result

def publish(videos):
    done=[read_retry(p) for p in (OUT/'videos').glob('*.json')]
    parts=['<!doctype html><html lang="it"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Dieci prove multispettrali OPERA–RDT</title><style>body{font:17px system-ui;max-width:1700px;margin:28px auto;padding:0 22px;color:#182b3c;background:#f8fafc}h1{font-size:30px}a{color:#125d8e}article{background:white;border:1px solid #d5dfe8;padding:18px;margin:24px 0;border-radius:10px;scroll-margin-top:15px}video{width:100%;background:#ddd}.grid{display:grid;grid-template-columns:repeat(5,1fr);gap:10px}.grid img{width:100%}.grid a{font-size:12px;overflow-wrap:anywhere}table{border-collapse:collapse;font-size:15px}td,th{padding:9px;border-bottom:1px solid #ccd5de;text-align:left}summary{cursor:pointer}select{font:inherit;padding:5px}@media(max-width:850px){.grid{grid-template-columns:repeat(2,1fr)}}</style>',
    f'<h1>OPERA–RDT: dieci prove multispettrali</h1><p><b>{len(done)}/10 video pronti</b>. Pagina di confronto separata: la galleria completa e il calcolo scientifico restano invariati. Ogni video mostra sei osservazioni reali a 15 minuti, su 75 minuti fisici; riproduzione a 2 fps.</p>',
    '<p><b>In alto a sinistra:</b> dominio 20°W–40°E, 30–60°N, WV6.2−IR10.8 e contorni RDT/radar; il rettangolo indica il dettaglio. <b>A fianco:</b> sei campi radiometrici nello stesso crop, senza maschere. <b>Sotto a sinistra:</b> IR10.8 grigio con tutti gli echi radar disponibili, senza filtro QI o soglia dBZ. <b>Sotto a destra:</b> WV−IR e gli stessi contorni filtrati della galleria.</p>',
    '<p>Radar filtrato: QI strettamente &gt;0,5, nucleo 50/supporto 40 dBZ, stessa maschera salvata; RDT_original invariato. Contorni opachi α=1. Nel radar non filtrato i codici ODIM <i>nodata</i> e <i>undetect</i> non sono valori dBZ: mancante/fuori copertura è tratteggiato in grigio, sotto rilevabilità lascia visibile IR. Tutti gli altri valori finiti sono mostrati, anche sotto 40 dBZ e con QI basso; gli estremi cromatici saturano senza eliminare dati.</p>',
    '<p>Il limite a 60°N è soltanto una prova di visualizzazione, non un confine fisico della convezione: il <a href="https://en.ilmatieteenlaitos.fi/thunderstorms-in-finland?doAsUserLanguageId=en_US">servizio meteorologico finlandese</a> documenta temporali forti anche fra 60 e 70°N. Nessun evento dell’archivio viene cancellato.</p>',
    '<details><summary>Canali, scale e interpretazione</summary><table><tr><th>Campo</th><th>Scala fissa</th><th>Indicazione, non classificatore</th></tr>']
    descriptions=['Confronto fra banda WV e finestra IR; vicino a zero/positivo può accompagnare sommità molto alte, ma non basta a certificare convezione.',
                  'Temperatura di brillanza: evidenzia sommità fredde e struttura termica; un’incudine fredda non coincide interamente con i nuclei radar.',
                  'Due livelli di sensibilità al vapore; differenza prossima a zero può accompagnare nubi profonde. È anche una componente del Convection RGB EUMETSAT.',
                  'Finestra sdoppiata: sensibilità a semitrasparenza, emissività e spessore ottico; influenzata anche dall’atmosfera e dall’angolo di vista.',
                  'Informazione complementare sulla fase e sulla microfisica; il segno da solo non identifica convezione.',
                  'Differenza con la banda CO₂, sensibile al contrasto fra nube e atmosfera/altezza; non è una misura diretta dell’altezza o della forza convettiva.']
    for f,d in zip(FIELDS,descriptions):parts.append(f'<tr><td>{f[0]}</td><td>{f[1]} / {f[2]} K</td><td>{d}</td></tr>')
    parts.extend(['</table><p>Le BTD hanno blu negativo, bianco a zero e rosso positivo; scala lineare sui due lati dello zero. IR10.8 è in grigio. Scale costanti in tutti gli esempi; cambiano solo i colori visualizzati, non gli input in Kelvin. La banda IR9.7 (ozono) rimane negli input ma non è inserita fra i sei pannelli per contenere il layout.</p>',
    '<p>Fonti: <a href="https://view.eumetsat.int/productviewer/productDetails/msg_fes%3Argb_convection?v=default">EUMETSAT Convection RGB</a>; <a href="https://nwcsaf.aemet.es/ci_description_2025">NWC SAF Convection Initiation</a>; <a href="https://resources.eumetrain.org/data/2/204/204.pdf">EUMeTrain: canali IR</a>. Il Convection RGB completo richiede bande visibili e IR3.9 che non sono nei nostri sette input: qui mostriamo soltanto differenze effettivamente disponibili.</p></details>',
    '<p><a href="../render/index.html">Galleria completa</a> · <a href="selection.json">Selezione dei dieci casi</a> · <a href="protocol.json">Protocollo della prova</a></p><label>Vai al caso: <select id="jump"><option value="">Scegli un esempio</option>'])
    for i,v in enumerate(videos,1):parts.append(f'<option value="{v["event_id"]}">{i:02d} · {v["start"][:16]} · {v["event_id"]}</option>')
    parts.append('</select></label><nav class="grid">')
    for v in videos:
        eid=v['event_id'];parts.append(f'<a href="#{eid}">{eid}<img loading="lazy" src="videos/{eid}.png"></a>')
    parts.append('</nav>')
    for i,v in enumerate(videos,1):
        eid=v['event_id'];e=v['source_event'];s=v['crop_metrics']
        parts.append(f'<article id="{eid}"><h2>{i:02d} · {eid}</h2><p>{v["start"]} – {v["end"]} UTC · centro {e["latitude"]:.2f}°N, {e["longitude"]:.2f}°E · picco intersezione {s["intersection_area"]["max"]:,} km² · picco area radar {s["radar_area"]["max"]:,} km²</p><video controls preload="none" poster="videos/{eid}.png"><source src="videos/{eid}.mp4" type="video/mp4"></video><p><a href="videos/{eid}.png">Immagine completa</a> · <a href="videos/{eid}.mp4">MP4</a> · <a href="../render/index.html#{eid}">Versione precedente</a> · <a href="#">Indice</a></p></article>')
    parts.append('<script>document.getElementById("jump").addEventListener("change",function(){if(this.value)location.hash=this.value});document.addEventListener("play",e=>{if(e.target.tagName==="VIDEO")document.querySelectorAll("video").forEach(v=>{if(v!==e.target)v.pause()})},true)</script></html>')
    target=OUT/'index.html';temp=target.with_suffix('.part.html');temp.write_text(''.join(parts),encoding='utf-8');temp.replace(target)

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--preview',action='store_true');parser.add_argument('--self-test',action='store_true');args=parser.parse_args()
    if args.self_test:
        a=np.arange(7,dtype=np.float32)[:,None,None]+np.zeros((7,3,4),np.float32)
        assert [x[0,0] for x in spectral(a)]==[-4,4,-1,-1,2,2]
        meta=dict(gain=.5,offset=-32,nodata=255,undetect=0)
        z,missing,und=raw_decode(np.array([0,1,20,144,254,255]),meta)
        np.testing.assert_equal(z,[np.nan,-31.5,-22,40,95,np.nan]);assert missing[-1] and und[0]
        assert in_domain(40,60) and not in_domain(40,60.01)
        print('Passed spectral signs, raw DBZH without thresholds, ODIM special codes and domain tests');return
    OUT.mkdir(exist_ok=True);(OUT/'videos').mkdir(exist_ok=True);m.OUT=OUT
    lock=w.acquire_file_lock(OUT/'render.lock');videos=choose();w.source.load_index()
    w.atomic(OUT/'protocol.json',dict(config=CONFIG,script_sha256=w.sha(__file__),source_protocol_sha256=w.sha(ROOT/'protocol.json'),
                                  science_unchanged=True,source_root=str(ROOT),selection='selection.json'))
    try:
        if args.preview:print(json.dumps(render(videos[0],True)));return
        for i,v in enumerate(videos):
            render(v);publish(videos);w.atomic(OUT/'progress.json',dict(stage='rendering',completed=i+1,total=10,errors={}))
        w.atomic(OUT/'progress.json',dict(stage='complete',completed=10,total=10,errors={}))
    finally:lock.close()

if __name__=='__main__':main()
