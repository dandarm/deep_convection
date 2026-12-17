"""Compact fixed display scales on exactly the same ten 75-minute cases."""
import json,shutil
from pathlib import Path
from matplotlib.colors import Normalize
from matplotlib.collections import LineCollection
from matplotlib.cm import ScalarMappable
import render_multispectral_trial10_btd5_20261215 as previous
base=previous.base
PREVIOUS=base.OUT
base.OUT=base.ROOT/'multispectral_trial10_compact_20261216'
base.FIELDS[:]=[
    ('WV 6.2 − IR 10.8',-5,5,[-5,0,5],'K','Contrasto WV / sommità'),
    ('IR 10.8',200,270,[200,235,270],'K','Temperatura di brillanza'),
    ('WV 6.2 − WV 7.3',-10,2,[-10,-5,0,2],'K','Contrasto fra bande WV'),
    ('IR 10.8 − IR 12.0',-2,4,[-2,0,2,4],'K','Split window / opacità'),
    ('IR 10.8 − IR 8.7',-3,3,[-3,0,3],'K','Fase / microfisica'),
    ('IR 13.4 − IR 10.8',-15,5,[-15,-5,0,5],'K','Assorbimento CO₂'),
]
base.CONFIG['display_revision']='compact_fixed_scales_20261216'
base.CONFIG['baseline_directory']=str(PREVIOUS)
base.CONFIG['training_input_transform']='unchanged raw Kelvin; display limits never enter training'
base.old.IR_SCALE=Normalize(200,270,clip=True)
base.figure=previous.figure

def diagnostics(v):
    e=v['source_event'];g=dict(base.np.load(base.w.source.geometry_path(e['grid_key'])))
    crop,ce=base.old.event_crop(e,g['x'],g['y'],96,base.old.check_grid(g['x']),base.old.check_grid(g['y']))
    reader=base.w.SnapshotReader(g,e['grid_key']);t=base.pd.Timestamp(v['poster_time']).to_pydatetime()
    try:a,valid=reader.load(t)
    finally:reader.close()
    data=base.style.frame(e,t);fields=base.spectral(a)
    fig=base.m.plt.figure(figsize=(12,8.5));fig.suptitle(f"{v['event_id']} | {t:%Y-%m-%d %H:%M} UTC",fontsize=11)
    for i,(name,lo,hi,ticks,unit,hint) in enumerate(base.FIELDS):
        row,col=divmod(i,3);left=.04+col*.33;bottom=.58-row*.46
        ax=fig.add_axes([left,bottom,.27,.32],projection=base.old.RSS_MAP)
        norm=Normalize(lo,hi,clip=True) if i==1 else base.old.TwoSlopeNorm(vmin=lo,vcenter=0,vmax=hi)
        cmap='gray_r' if i==1 else base.old.BTD_COLORS
        base.old.layer(ax,fields[i][crop],ce,cmap,norm);base.old.map_context(ax,ce,borders=False)
        ax.add_collection(LineCollection(base.style.unpack(data,'radar'),colors=[base.style.RADAR_COLOR],linewidths=.85,alpha=1,zorder=5,transform=base.old.RSS_MAP))
        ax.set_title(name,fontsize=10)
        bar=fig.colorbar(ScalarMappable(norm=norm,cmap=cmap),cax=fig.add_axes([left,bottom-.035,.27,.012]),orientation='horizontal',ticks=ticks,extend='both')
        bar.ax.tick_params(labelsize=8);bar.set_label(unit,fontsize=8,labelpad=1)
    fig.text(.5,.015,'Stesso crop e istante in tutti i pannelli · verde: identico contorno radar filtrato · BTD: bianco a zero',ha='center',fontsize=9)
    fig.savefig(base.OUT/'videos'/f"{v['event_id']}.radar_comparison.png",dpi=130);base.m.plt.close(fig)

def publish(videos):
    previous.original_publish(videos)
    path=base.OUT/'index.html';text=path.read_text(encoding='utf-8')
    text=text.replace('<title>Dieci prove multispettrali OPERA–RDT</title>','<title>OPERA–RDT: scale radiometriche ristrette</title>')
    text=text.replace('<h1>OPERA–RDT: dieci prove multispettrali</h1>',
        '<h1>OPERA–RDT: scale radiometriche ristrette</h1><p>Gli stessi dieci casi con maggiore contrasto nei range di interesse. Scale fisse per tutti i video; bianco a zero per le differenze. <a href="../multispectral_trial10_btd5_20261215/index.html">Confronta con le scale precedenti</a>. Dati radiometrici, timestamp e maschere sono identici.</p><p><b>Per valutare visivamente il radar:</b> sotto ogni video è disponibile una figura con lo stesso contorno verde riportato su tutti i sei campi al medesimo istante. Nei video i piccoli pannelli rimangono radiometria pulita.</p><p>Lo zero è un riferimento utile per le BTD, ma il segnale non è sempre centrato a zero: split-window spesso positivo, bande WV/CO₂ spesso negative. IR10.8 è una temperatura assoluta. Una differenza vicina a zero può accompagnare nubi alte/opache anche fuori dai nuclei radar intensi.</p>')
    marker='<label>Vai al caso:'
    text=text.replace(marker,previous.intuitive_guide()+'''<details><summary>Visualizzazione e normalizzazione per VideoMAE</summary>
    <p>Le scale di questa pagina cambiano soltanto i colori. Il modello riceve sette bande numeriche in Kelvin con una sola media e deviazione standard globali, calcolate sul training split. La differenza fra due bande resta esattamente (T₁−T₂)/σ. La sottrazione fra bande è un’operazione lineare che la proiezione Conv3d può rappresentare.</p>
    <p>Normalizzare ciascuna clip o banda separatamente cambierebbe il significato delle differenze e dei livelli assoluti. Saturare gli input a queste soglie eliminerebbe informazione. Il protocollo corrente mantiene la trasformazione globale condivisa e norm_pix_loss=False.</p>
    <p>Una piccola differenza numerica è rappresentabile; non è garantito che la loss di ricostruzione le dia abbastanza importanza. Rumore strumentale, precisione del formato, aggregazione nelle patch e obiettivi di ricostruzione possono limitare ciò che emerge. Eventuali loss ausiliarie sulle BTD o sui gradienti sarebbero esperimenti separati, con controllo sulla stessa validation e senza usare RDT/radar per selezionare il pretraining.</p>
    <p>Questi dieci casi sono selezionati perché radar e RDT coincidono: l’accordo visivo con RDT non è una validazione indipendente, perché RDT deriva dagli stessi canali SEVIRI. La predicibilità del radar richiederà eventi e nubi di confronto indipendenti, copertura radar valida e valutazione su anni/date separate.</p></details>'''+marker)
    for v in videos:
        eid=v['event_id'];needle=f'<a href="videos/{eid}.png">Immagine completa</a>'
        text=text.replace(needle,f'<a href="videos/{eid}.radar_comparison.png">Sei campi con lo stesso contorno radar</a> · '+needle)
    if (base.OUT/'scale_statistics.json').exists():
        data=base.w.read(base.OUT/'scale_statistics.json')
        rows=['<details><summary>Saturazione delle nuove scale nei dieci esempi</summary><p>Percentuali dei pixel nelle maschere convettive RDT sui 60 frame, pesate per pixel-frame. Descrivono questi casi selezionati, non tutto l’archivio.</p><table><tr><th>Campo</th><th>Scala [K]</th><th>Saturazione totale</th></tr>']
        for f in data['fields']:
            d=f['populations']['rdt_convective'];lo,hi=f['original_limits']
            rows.append(f'<tr><td>{f["name"]}</td><td>{lo} / {hi}</td><td>{d["percent_below"]+d["percent_above"]:.2f}%</td></tr>')
        rows.append('</table><p><a href="scale_statistics.json">Statistiche complete per crop, RDT e radar</a>. La saturazione riduce il dettaglio degli estremi; gli input numerici conservano i valori originali.</p></details>')
        text=text.replace(marker,''.join(rows)+marker)
    path.write_text(text,encoding='utf-8')

base.publish=publish

if __name__=='__main__':
    base.OUT.mkdir(exist_ok=True)
    source=PREVIOUS/'selection.json';target=base.OUT/'selection.json'
    if target.exists() and target.read_bytes()!=source.read_bytes():raise ValueError('Different trial selection')
    if not target.exists():shutil.copyfile(source,target)
    base.main()
    videos=base.w.read(target)['videos']
    for v in videos:diagnostics(v)
    publish(videos)
    proto=base.w.read(base.OUT/'protocol.json');proto['scale_override_source_sha256']=base.w.sha(__file__)
    proto['baseline_selection_sha256']=base.w.sha(source);base.w.atomic(base.OUT/'protocol.json',proto)
