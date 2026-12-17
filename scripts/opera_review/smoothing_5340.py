import numpy as np, json,h5py,hashlib
from pathlib import Path
from scipy import ndimage as nd
import render_event_full_domain as o
from matplotlib.colors import ListedColormap,BoundaryNorm
root=Path(__file__).parent/'full_archive_qi_gt050_rdt_overlap_20261214'
out=root/'audit_5340'/'smoothing';out.mkdir(exist_ok=True)
v=json.loads((root/'multispectral_trial10_compact_20261216/videos/opera_rdt_s0877_e0005340.json').read_text(encoding='utf8'))
e=v['source_video']['source_event']
g=np.load(root/'inventory/geometries'/f"{e['grid_key']}.npz")
_,ce=o.event_crop(e,g['x'],g['y'],96,o.check_grid(g['x']),o.check_grid(g['y']))
ok,r,c=o.indices_on_radar(np.linspace(*ce[:2],750),np.linspace(ce[3],ce[2],750),2000)
assert ok.all()
p=json.loads((root/'render/references/palette.json').read_text())
pal=ListedColormap(np.array(p['colors_rgb'])/255)
norm=BoundaryNorm(p['bounds_dbz'],11,clip=True)
rows=[]
for i,f in enumerate(v['frames']):
 a=np.load(out.parent/f'{i}.npz')
 path=Path(f['radar_path'])
 assert hashlib.sha256(path.read_bytes()).hexdigest()==f['radar_sha256']
 with h5py.File(path) as h:z,q=[h[k+'/data1/data'][:] for k in ['dataset1','dataset2']]
 known=(z==-8888000)|((z>=-100)&(z<=95))
 good=known&(q>.5)&(q<=1)
 seed=good&(z>=50);support=good&(z>=40)
 y,x=np.mgrid[-2:3,-2:3]
 closed=(nd.binary_closing(support,structure=x*x+y*y<=4)|support)&good
 plain=nd.binary_propagation(seed,mask=support)
 region=nd.binary_propagation(seed,mask=closed)
 filt=lambda field:nd.gaussian_filter(field.astype(float),2,mode='constant',truncate=4)
 cov=filt(known)
 valid=good&(z>=5)&(cov>=.95-1e-12)
 pre=region&valid
 cur=valid&(filt(region)>=.5*cov)
 rr,cc=a['rr'],a['cc'];inside=a['inside']
 assert np.array_equal(cur[rr,cc],a['current'])
 def n(b):return int((b[rr,cc]&inside).sum())
 def show(b):return b[r,c].reshape(ok.shape)
 row=dict(time=f['time'],seeds=n(seed),plain=n(plain),pre=n(pre),current=n(cur),removed=n(pre&~cur),added=n(cur&~pre),lost_seeds=n(seed&~cur),coverage_losses=n(seed&~valid))
 print(row,flush=True);rows.append(row)
 fig,axs=o.plt.subplots(2,2,figsize=(10,10.8))
 fig.subplots_adjust(left=.025,right=.975,bottom=.064,top=.914,hspace=.145,wspace=.015)
 fig.suptitle(f['time'][:16].replace('T',' ')+' UTC    /    OPERA    ·    evento 02',fontsize=15,fontweight='bold',color='#162946',y=.982)
 fig.text(.5,.941,'QI > 0,5   ·   nucleo ≥ 50 dBZ   ·   supporto ≥ 40 dBZ   ·   griglia radar 2 km',ha='center',fontsize=10)
 ax=axs.flat[0];ax.imshow(np.ma.masked_where((show(z)<-100)|(show(z)>95),show(z)),cmap=pal,norm=norm,interpolation='nearest')
 ax.set_title('A    Echi senza filtro QI  ·  ciano chiaro ≥ 50 dBZ',fontsize=10)
 for ax,b,title in zip(list(axs.flat)[1:],[plain,pre,cur],['B    Senza chiusura né smoothing','C    Chiusura, senza smoothing','D    Attuale, con smoothing']):
  code=np.where(show(b),1,0);code[show(seed&b)]=2;code[show(seed&~b)]=3
  ax.imshow(code,cmap=ListedColormap(['#eff3f7','#82d8ad','#006641','#cc2456']),vmin=0,vmax=3,interpolation='nearest')
  ax.set_title(f'{title}  ·  {n(b)*4:,} km²'.replace(',',' '),fontsize=10)
 for ax in axs.flat:ax.axis('off')
 fig.text(.5,.031,'Verde scuro = nuclei inclusi     /     Verde chiaro = resto della maschera     /     Rosa = nuclei esclusi',ha='center',fontsize=10)
 fig.savefig(out/f'{i}.png',dpi=130);o.plt.close(fig)
(out/'results.json').write_text(json.dumps(rows,indent=2))
