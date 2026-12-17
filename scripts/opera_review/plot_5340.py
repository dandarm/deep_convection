from pathlib import Path
import numpy as np,json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.colors import ListedColormap,BoundaryNorm
from pyproj import Transformer
import render_event_full_domain as o
root=Path(__file__).parent/'full_archive_qi_gt050_rdt_overlap_20261214'
out=root/'audit_5340'
rows=json.loads((out/'audit.json').read_text())
p=json.loads((root/'render/references/palette.json').read_text())
pal=ListedColormap(np.array(p['colors_rgb'])/255)
norm=BoundaryNorm(p['bounds_dbz'],11,clip=True)
colors=['#edf1f5','#121827','#be3d25','#ffa72e','#7635a0','#1464d2','#00834a']
names=['','128 dBZ','QI < 0,5','QI = 0,5','Copertura','Smoothing','Inclusi']
v=json.loads((root/'render/videos/opera_rdt_s0877_e0005340.json').read_text())['source_event']
g=np.load(root/'inventory/geometries'/f"{v['grid_key']}.npz")
_,ce=o.event_crop(v,g['x'],g['y'],96,o.check_grid(g['x']),o.check_grid(g['y']))
x=np.linspace(ce[0],ce[1],660);y=np.linspace(ce[3],ce[2],660)
ok,rr,cc=o.indices_on_radar(x,y,2000)
assert ok.all()
page=['''<!doctype html><html lang="it"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>02 · Diagnosi maschera OPERA</title><style>body{font:17px system-ui;color:#162946;max-width:1600px;margin:2% auto;padding:0 2%}button{padding:9px 16px;margin:3px;background:#edf1f5;border:0;border-radius:6px;cursor:pointer;font:inherit}button.on,tr.on{background:#134a70;color:white}img{width:100%}td,th{padding:7px 12px;text-align:right}table{border-collapse:collapse;font-variant-numeric:tabular-nums}a{color:#145487}section{overflow:auto}p{max-width:1100px}</style>
<h2>02 · Dove finiscono gli echi da 50 dBZ in su?</h2>
<p>7–8 settembre 2022 · Orari UTC · <a href="../multispectral_trial10_compact_20261216/index.html#opera_rdt_s0877_e0005340">Video originale</a> · <a href="audit.json">Conteggi</a></p>
<nav>''']
for i,row in enumerate(rows):
 a=np.load(out/f'{i}.npz')
 r=rr-a['rr'].min();c=cc-a['cc'].min()
 def display(k):return a[k][r,c].reshape(ok.shape)
 z=display('z');cat=display('cat');cur=display('current');var=display('variant')
 assert np.all(var>=cur) and np.all(cat[var&~cur]==5)
 fig,axes=plt.subplots(1,3,figsize=(15,6.1))
 fig.subplots_adjust(left=.015,right=.985,top=.835,bottom=.105,wspace=.045)
 fig.suptitle(row['time'].replace('T',' ')[:16]+' UTC   /   OPERA   ·   s0877_e0005340',fontsize=15,fontweight='bold',color='#162946')
 for ax in axes:ax.axis('off')
 axes[0].imshow(np.ma.masked_where(z< -100,z),cmap=pal,norm=norm,interpolation='nearest')
 axes[0].set_title('Echi OPERA e contorno attuale')
 axes[0].contour(cur.astype(float),[.5],colors='#102033',linewidths=1.65)
 axes[0].contour(cur.astype(float),[.5],colors='#36ff78',linewidths=.85)
 axes[1].imshow(cat,cmap=ListedColormap(colors),vmin=0,vmax=6,interpolation='nearest')
 axes[1].set_title('Esito dei soli pixel ciano chiaro')
 axes[2].imshow(np.where(cur,1,np.where(var,2,0)),cmap=ListedColormap([colors[0],colors[6],colors[5]]),vmin=0,vmax=2,interpolation='nearest')
 axes[2].set_title(f"Prova con nuclei protetti  ·  +{row['added']*4} km²")
 fig.legend(handles=[Patch(color=colors[k],label=names[k]) for k in (6,2,3,5,1)],loc='lower center',ncol=5,frameon=False,bbox_to_anchor=(.5,.033))
 fig.text(.5,.015,'Al centro il blu indica gli echi esclusi dallo smoothing. A destra il blu mostra solo quelli recuperati nella prova.',ha='center',fontsize=10)
 fig.savefig(out/f'frame{i}.png',dpi=125);plt.close(fig)
 page.append(f'<button onclick="show({i})">{row["time"][11:16]}</button>')
page.append('''</nav><a id="zoom"><img id="frame" alt="Radar, cause di esclusione e variante"></a>
<p>La prima mappa riprende la palette originale. Il ciano chiarissimo comprende tutti i valori ≥50 dBZ, anche quattro valori anomali a 128 dBZ. Il turchese più scuro rappresenta echi deboli. Clic sull’immagine per ingrandire.</p>
<section><table><thead><tr><th>UTC</th><th>Ciano chiaro</th><th>128 dBZ</th><th>QI &lt; 0,5</th><th>QI = 0,5</th><th>Smoothing</th><th>Inclusi ≥50</th><th>Recuperabili</th></tr></thead><tbody>''')
for i,row in enumerate(rows):
 assert row['coverage']==0 and row['cyan']==sum(row[k] for k in ['invalid','low','equal','smooth','kept'])
 page.append(f'<tr onclick="show({i})"><td>'+row['time'][11:16]+'</td>'+''.join(f'<td>{row[k]}</td>' for k in ['cyan','invalid','low','equal','smooth','kept','added'])+'</tr>')
page.append('''</tbody></table></section><p>Ogni pixel nativo OPERA vale 4 km². I conteggi usano i centri dentro il ritaglio. Le aree verdi a destra includono anche il supporto sotto 50 dBZ. La colonna finale è un sottoinsieme della colonna Smoothing.</p>
<p>La prova conserva la maschera originale e aggiunge solo pixel ≥50 dBZ entro i limiti di validità, con QI &gt;0,5, appartenenti a gruppi di almeno tre pixel così definiti, connessi anche in diagonale. Il calcolo usa la griglia completa prima del ritaglio. La soglia di tre pixel è esplorativa. Può recuperare anche artefatti coerenti. La selezione dell’archivio resta quella originale.</p>
<script>function show(i){document.querySelectorAll('button,tbody tr').forEach((el,k)=>el.classList.toggle('on',k%6===i));document.getElementById('zoom').href=document.getElementById('frame').src='frame'+i+'.png'}show(0)</script></html>''')
(out/'index.html').write_text(''.join(page),encoding='utf8')
