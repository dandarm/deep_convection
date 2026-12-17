import full_archive_renderer_20261214 as ar
import gallery_area_metrics_20261215 as gm
import numpy as np,h5py,json,hashlib
from scipy import ndimage as nd
from matplotlib.colors import ListedColormap,BoundaryNorm
from matplotlib.patches import Patch
from matplotlib.collections import LineCollection
w=ar.w;s=ar.style;m=s.m;o=m.old;plt=m.plt
eid='opera_rdt_s0877_e0005340'
out=w.ROOT/'audit_5340';out.mkdir(exist_ok=True)
v=w.read(ar.OUT/'videos'/f'{eid}.json');e=v['source_event'];g=gm.geometry(e['grid_key'])
inside,ri,rr,cc,iy,ix=gm.crop_map(v,g)
assert np.array_equal(inside,ri)
box=np.s_[rr.min():rr.max()+1,cc.min():cc.max()+1]
crop,ce=o.event_crop(e,g['x'],g['y'],96,o.check_grid(g['x']),o.check_grid(g['y']))
ok,r,c=o.crop_radar_mapping(ce,2000)
pal=m.eumetnet_palette()
rows=[]
for i,t in enumerate(w.source.timeline(e)):
 p=o.radar_path('odyssey',t)
 with h5py.File(p) as f:
  z,q=[f[k+'/data1/data'][:] for k in ['dataset1','dataset2']]
  for k in ['dataset1','dataset2']:
   a=f[k+'/what'].attrs
   assert (a['gain'],a['offset'],a['nodata'],a['undetect'])==(1,0,-9999000,-8888000)
 current,z2,meta=w.radar(t)
 assert np.array_equal(z,z2)
 saved=gm.arrays(str(w.sequence_dir(877)/'frames'/f'{t:%Y%m%dT%H%M}.npz'))['radar']
 assert np.array_equal(saved,current)
 data=s.frame(e,t)
 assert np.array_equal(np.isfinite(data['radar_crop_z'][ok]),current[r,c])
 rx=(np.arange(1900)+.5)*2000;ry=-(np.arange(2200)+.5)*2000
 check={};s.pack(check,'radar',s.reproject_lines(s.segments(rx,ry,current),ar.Transformer.from_crs(o.OPERA_CRS,o.RSS_CRS,always_xy=True)))
 for k in check:np.testing.assert_allclose(check[k],data[k],atol=.001,rtol=0)
 known=(z==-8888000)|((z>=-100)&(z<=95))
 good=(q>.5)&(q<=1)
 seed=(z>=50)&known&good
 support=(z>=40)&known&good
 lab,n=nd.label(seed,np.ones((3,3)));counts=np.bincount(lab.ravel())
 variant=current|(seed&(counts[lab]>=3))
 coverage=nd.gaussian_filter(known.astype(float),2,truncate=4,mode='constant')
 cat=np.zeros(z.shape,np.uint8)
 cat[(z>=50)&~known]=1
 cat[(z>=50)&known&(q<.5)]=2
 cat[(z>=50)&known&(q==.5)]=3
 cat[seed&~current&(coverage<.95-1e-12)]=4
 cat[seed&~current&(coverage>=.95-1e-12)]=5
 cat[seed&current]=6
 assert np.array_equal(cat>0,z>=50)
 def count(mask):return int(np.sum(mask[box]&inside))
 row=dict(time=t.isoformat(),cyan=count(z>=50),invalid=count(cat==1),low=count(cat==2),equal=count(cat==3),coverage=count(cat==4),smooth=count(cat==5),kept=count(cat==6),added=count(variant&~current),mask=count(current),max_valid=float(z[box][inside&known[box]].max()))
 rows.append(row);print(row,flush=True)
 np.savez_compressed(out/f'{i}.npz',z=z[box],q=q[box],cat=cat[box],current=current[box],variant=variant[box],inside=inside,rr=rr,cc=cc)
w.atomic(out/'audit.json',rows)
