"""Identical ten cases and masks; change only WV062-IR108 display to +/-5 K."""
import json,shutil
from pathlib import Path
import render_multispectral_trial10_20261215 as base
from matplotlib.colors import Normalize

PREVIOUS=base.OUT
base.OUT=base.ROOT/'multispectral_trial10_btd5_20261215'
base.FIELDS[0]=('WV 6.2 − IR 10.8',-5,5,[-5,0,5],'K','Contrasto WV / sommità')
base.old.BTD_SCALE=Normalize(-5,5,clip=True)
base.old.BTD_TICKS=[-5,-2.5,0,2.5,5]
base.CONFIG['wv_ir_display_limits_k']=[-5,5]
base.CONFIG['baseline_directory']=str(PREVIOUS)
original_figure=base.figure
original_publish=base.publish

def intuitive_guide():
    return '''<details open><summary>Come leggere intuitivamente questi sei campi</summary>
    <p>Il satellite misura radiazione, espressa come <b>temperatura di brillanza</b>: non è un termometro immerso nella nube. Ogni banda vede una combinazione diversa di nube, atmosfera e superficie. Sottrarre due bande mette in evidenza ciò che esse vedono diversamente; non sottrae necessariamente le temperature di due strati ben definiti. Nelle differenze, 1 K equivale a 1 °C.</p>
    <p><b>IR 10.8: quanto appare fredda la sommità?</b> È la vista termica di riferimento. Per una nube spessa, una sommità fredda spesso indica una nube alta. Serve a riconoscere torri fredde, incudini e la loro evoluzione. Una vasta incudine può restare fredda quando i moti ascendenti più forti occupano solo una piccola parte: freddo non significa automaticamente radar intenso ovunque.</p>
    <p><b>WV 6.2 − IR 10.8: quanto è diversa la vista del vapore dalla vista della nube?</b> WV6.2 è sensibile al vapore dell’alta troposfera; IR10.8 vede più direttamente superficie o sommità. Con superficie/nube bassa più calda la differenza tende a essere molto negativa. Quando una nube spessa sale molto in alto, le due viste possono avvicinarsi: la differenza tende a zero. Piccoli positivi possono accompagnare sommità particolarmente alte, con il contributo di vapore sopra una sommità fredda. Non sono una prova univoca di overshooting o di intensità radar. Con −5/+5, −2 K diventa un blu più evidente e +2 K un rosso più evidente; −20 e −6 K diventano entrambi blu saturo.</p>
    <p><b>WV 6.2 − WV 7.3: le due viste del vapore vedono ancora livelli diversi?</b> WV6.2 pesa normalmente livelli più alti e freddi rispetto a WV7.3. La differenza è quindi spesso negativa. Una nube alta e spessa può dominare entrambe le bande, avvicinandole a zero. È un secondo indizio di sommità alta/opaca, parzialmente ridondante con WV−IR; non è una misura diretta dell’umidità né della velocità ascensionale.</p>
    <p><b>IR 10.8 − IR 12.0: la nube si comporta come uno schermo opaco o lascia filtrare altro?</b> Sono due finestre IR simili. Una nube molto spessa può avere temperature simili nelle due bande; con cirri semitrasparenti il diverso assorbimento/emissività e la radiazione sottostante possono separarle. Il contrasto aiuta a distinguere parti spesse dell’incudine e veli sottili. Influiscono anche vapore, geometria e superficie. La guida RGB EUMeTrain usa spesso IR12−IR10.8: qui il segno è l’opposto.</p>
    <p><b>IR 10.8 − IR 8.7: quali differenze di emissività e fase emergono?</b> Acqua liquida e ghiaccio non emettono allo stesso modo alle due lunghezze d’onda. Questa differenza offre un indizio sulla fase, insieme agli altri campi; nella lettura operativa microfisica tende a essere più grande per nubi d’acqua e più piccola per nubi di ghiaccio. Da sola non identifica fase, dimensione dei cristalli o convezione, soprattutto con nubi sottili e superficie visibile.</p>
    <p><b>IR 13.4 − IR 10.8: quanto interviene la banda di assorbimento della CO₂?</b> IR13.4 include più informazione atmosferica rispetto alla finestra IR10.8. Il confronto aggiunge sensibilità alla struttura verticale e all’altezza/opacità della nube. Su nubi alte e spesse le viste possono avvicinarsi, ma il segno dipende anche dal profilo atmosferico: non è una conversione diretta in chilometri. Le retrieval operative usano ulteriori informazioni e trasferimento radiativo.</p>
    <p>Questi campi sono utili in combinazione e nel tempo. I segnali di fase/opacità aiutano a interpretare la nube; il raffreddamento e l’evoluzione aiutano a interpretarne la dinamica. Nessun colore singolo equivale a una misura di convezione intensa.</p>
    <p>Riferimenti: <a href="https://resources.eumetrain.org/data/2/204/204.pdf">bande IR e funzioni di sensibilità</a>; <a href="https://www.eumetrain.org/rgb-resources/high-opaque-clouds-0">nubi alte e differenza WV6.2−WV7.3</a>; <a href="https://eumetrain.org/sites/default/files/2025-03/24_micro_QG.pdf">microfisica: finestre IR e fase</a>; <a href="https://www-cdn.eumetsat.int/files/2020-04/pdf_conf_p_s5_24_stastka_p.pdf">WV−IR, CO₂ e sommità profonde</a>.</p></details>'''

def figure(*args,**kwargs):
    result=original_figure(*args,**kwargs);fig=result[0]
    # The unchanged base renderer has fixed ticks on the lower WV-IR colorbar.
    for ax in fig.axes:
        if ax.get_xlabel().startswith('WV 6.2 − IR 10.8 [K]'):
            ax.set_xticks([-5,-2.5,0,2.5,5]);ax.set_xlim(-5,5)
    return result

def publish(videos):
    original_publish(videos)
    p=base.OUT/'index.html';text=p.read_text(encoding='utf-8')
    text=text.replace('<title>Dieci prove multispettrali OPERA–RDT</title>','<title>OPERA–RDT: WV−IR da −5 a +5 K</title>')
    text=text.replace('<h1>OPERA–RDT: dieci prove multispettrali</h1>',
        '<h1>OPERA–RDT: WV−IR da −5 a +5 K</h1><p><b>Scala WV6.2−IR10.8 ristretta:</b> blu saturo a ≤−5 K, bianco a 0 K, rosso saturo a ≥+5 K. Vale per mappa, dettaglio radiometrico e sovrapposizione. <a href="../multispectral_trial10_20261215/index.html">Confronta gli stessi dieci casi con −10/+10 K</a>. Le altre cinque scale, i frame e i contorni sono identici.</p>')
    marker='<label>Vai al caso:'
    text=text.replace(marker,intuitive_guide()+marker)
    if (base.OUT/'comparison_wv_ir.png').exists():
        text=text.replace(marker,'<details><summary>Confronto immediato −10/+10 e −5/+5 sullo stesso istante</summary><img src="comparison_wv_ir.png" alt="Confronto delle due scale WV−IR con contorni identici" style="width:100%;max-width:1560px"></details>'+marker)
    report=PREVIOUS/'scale_statistics.json'
    if report.exists():
        data=json.loads(report.read_text(encoding='utf-8'))
        rows=['<details><summary>Quanto sono adatte le scale? Misure sui 60 frame</summary><p>Statistiche dei soli dieci casi selezionati: percentili 5–95% e saturazione sulle aree convettive RDT nel crop. Pixel e tempi hanno pari peso; non sono statistiche climatiche dell’archivio.</p><table><tr><th>Campo</th><th>P5–P95 [K]</th><th>Saturazione con la scala attuale</th></tr>']
        for i,f in enumerate(data['fields']):
            d=f['trial_populations']['rdt_convective'] if i==0 else f['populations']['rdt_convective']
            q=d['quantiles'];rows.append(f'<tr><td>{f["name"]}</td><td>{q["p05"]:.2f} / {q["p95"]:.2f}</td><td>{d["percent_below"]+d["percent_above"]:.2f}%</td></tr>')
        rows.append('</table><p><a href="scale_statistics.json">Statistiche complete per crop, RDT e radar</a>. Una scala ampia può dare poco contrasto anche quando non satura: per ora le altre scale restano fisse per isolare il confronto WV−IR.</p></details>')
        text=text.replace(marker,''.join(rows)+marker)
        shutil.copyfile(report,base.OUT/'scale_statistics.json')
    p.write_text(text,encoding='utf-8')

base.figure=figure;base.publish=publish

if __name__=='__main__':
    base.OUT.mkdir(exist_ok=True)
    source=PREVIOUS/'selection.json';target=base.OUT/'selection.json'
    if target.exists() and target.read_bytes()!=source.read_bytes():raise ValueError('Trial cases differ from baseline')
    if not target.exists():shutil.copyfile(source,target)
    base.main()
    proto=base.w.read(base.OUT/'protocol.json')
    proto['scale_override_source_sha256']=base.w.sha(__file__)
    proto['baseline_selection_sha256']=base.w.sha(source)
    base.w.atomic(base.OUT/'protocol.json',proto)
