"""Diagnostic regional supervision only; no training manifest or radar edits.

Low-QI measured reflectivities contribute only to an exploratory support map,
not certified positives. In particular 04149 remains on review hold.
"""
from datetime import datetime, timedelta
import json
from pathlib import Path
import sys

import cartopy.crs as ccrs
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, BoundaryNorm, Normalize
from matplotlib.patches import Patch
import numpy as np
from pyproj import CRS, Transformer
from scipy.ndimage import distance_transform_edt
import xarray as xr

BASE=Path(__file__).resolve().parent
sys.path.insert(0,str(BASE))
import investigate_04149_qi_mechanism as radar
import render_event_full_domain as render

OUT=BASE/'area_duration_2022/coverage_and_radial_review_04149/regional_supervision_prototype'
ZARR=Path(r'E:\Datasets\MSG-SEVIRI\2022\20220701.zarr')
MAP=ccrs.LambertAzimuthalEqualArea(central_longitude=10,central_latitude=55,false_easting=1950000,false_northing=-2100000)


def nearest_indices(axis,values):
    axis=np.asarray(axis);diff=np.diff(axis)
    if not len(diff) or not(np.all(diff>0) or np.all(diff<0)):
        raise ValueError('Axis must be strictly monotonic')
    descending=axis[0]>axis[-1]
    ordered=axis[::-1] if descending else axis
    finite=np.isfinite(values)
    inside=finite&(values>=ordered[0])&(values<=ordered[-1])
    safe=np.where(finite,values,ordered[0])
    right=np.clip(np.searchsorted(ordered,safe),1,len(ordered)-1)
    pick=np.where(abs(safe-ordered[right-1])<=abs(safe-ordered[right]),right-1,right)
    return (len(axis)-1-pick if descending else pick),inside


def satellite_mapping(ds,x,y):
    crs=CRS.from_wkt(ds.attrs['projection_wkt'])
    east,north=Transformer.from_crs(render.OPERA_CRS,crs,always_xy=True).transform(x,y)
    col,xc=nearest_indices(ds.x.values,east)
    row,yc=nearest_indices(ds.y.values,north)
    return row,col,xc&yc


def satellite_frame(ds,stamp,mapping):
    row,col,inside=mapping
    exact=np.flatnonzero(ds.time.values==np.datetime64(stamp))
    if len(exact)!=1:raise ValueError(f'Missing or duplicate SEVIRI time {stamp}')
    r0,r1=int(row[inside].min()),int(row[inside].max())+1
    c0,c1=int(col[inside].min()),int(col[inside].max())+1
    pair=ds.seviri.sel(channel=['WV_062','IR_108']).isel(time=int(exact[0]),y=slice(r0,r1),x=slice(c0,c1)).transpose('channel','y','x').values
    wv=pair[0][np.clip(row-r0,0,r1-r0-1),np.clip(col-c0,0,c1-c0-1)]
    ir=pair[1][np.clip(row-r0,0,r1-r0-1),np.clip(col-c0,0,c1-c0-1)]
    valid=inside&np.isfinite(wv)&np.isfinite(ir)&(wv>=100)&(wv<=400)&(ir>=100)&(ir<=400)
    return np.where(valid,ir,np.nan),np.where(valid,wv-ir,np.nan)


def collect_edges(z,q,detected,qvalid,ir,btd,radius,mapping):
    row,col,inside=mapping
    sets=[]
    for orient,(a,b) in enumerate(((np.s_[:,:-1],np.s_[:,1:]),(np.s_[:-1,:],np.s_[1:,:]))):
        allowed=detected&qvalid&(z>=5)&np.isfinite(ir)&np.isfinite(btd)&(radius>=10)&(radius<=140)
        keep=allowed[a]&allowed[b]
        mean_z=(z[a]+z[b])/2;mean_r=(radius[a]+radius[b])/2
        classes=q>=.2-1e-6
        cross=classes[a]!=classes[b]
        same_sat=(row[a]==row[b])&(col[a]==col[b])
        # Match comparisons by radius, reflectivity, and edge orientation.
        strata=(mean_r//10).astype(int)*100+(mean_z//5).astype(int)*2+orient
        sets.append(dict(cross=cross[keep],same_sat=same_sat[keep],stratum=strata[keep],
                         dz=abs(z[a]-z[b])[keep],dir=abs(ir[a]-ir[b])[keep],dbtd=abs(btd[a]-btd[b])[keep]))
    return {key:np.concatenate([item[key] for item in sets]) for key in sets[0]}


def weighted_quantile(values,weights,p):
    order=np.argsort(values);v=values[order];w=weights[order]
    return float(v[np.searchsorted(np.cumsum(w),p*w.sum(),side='left')])


def summarize_edges(edges):
    cross=edges['cross'];distinct=~edges['same_sat']
    boundary=cross&distinct
    control=~cross&distinct
    weights=np.zeros(len(cross),dtype=float)
    comparable=np.zeros(len(cross),dtype=bool)
    for group in np.unique(edges['stratum'][boundary]):
        b=boundary&(edges['stratum']==group);c=control&(edges['stratum']==group)
        if c.sum()>=5:
            weights[c]=b.sum()/c.sum();comparable |= b
    result=dict(native_edge_length_km=2,boundary_edges=int(cross.sum()),
                same_seviri_pixel_fraction_on_boundaries=float(edges['same_sat'][cross].mean()),
                distinct_seviri_pixel_comparable_boundary_edges=int(comparable.sum()),
                matching='radius 10km bins, mean DBZH 5dBZ bins, horizontal/vertical orientation',
                limitations='Five correlated frames, one event; nearest-neighbour SEVIRI mapping, no parallax correction. Not a test of truth of low-QI radar values.')
    for key in ('dz','dir','dbtd'):
        result[key]={}
        for name,mask,w in [('boundary',comparable,np.ones(comparable.sum())),('matched_control',weights>0,weights[weights>0])]:
            values=edges[key][mask]
            result[key][name]=dict(median=weighted_quantile(values,w,.5),p90=weighted_quantile(values,w,.9),mean=float(np.average(values,weights=w)))
    return result


def regional_fields(z,q,detected,qvalid,block=10):
    strong=detected&(z>=45)
    anchors=strong&qvalid&(q>=.2-1e-6)
    if anchors.any():near=distance_transform_edt(~anchors,sampling=2)<=10
    else:near=np.zeros(z.shape,dtype=bool)
    # No dBZ is modified or invented. Low QI means >0 but below 0.2 here.
    contextual=anchors|(strong&qvalid&(q>0)&near)
    h,w=z.shape;h=h//block*block;w=w//block*block
    def avg(field):return field[:h,:w].reshape(h//block,block,w//block,block).mean(axis=(1,3))
    lower=avg(anchors);support=avg(contextual);raw=avg(strong)
    return dict(lower=lower,contextual=support,raw=raw,anchors=anchors,contextual_pixels=contextual,
                strong_pixels=strong,block_radar_pixels=block,regional_side_km=block*2,
                detected_echo_fraction=avg(detected),
                caveat='Detected echo fraction is not coverage: UNDETECT is excluded here. No negatives or final labels generated.')


def plot(z,q,detected,qvalid,ir,fields,extent):
    fig,axes=plt.subplots(2,3,figsize=(13,10.2),subplot_kw=dict(projection=MAP))
    axes=axes.ravel();fraction_norm=Normalize(0,.5)
    for ax in axes:
        ax.set_extent(extent,crs=MAP);ax.coastlines(resolution='50m',color='#27333e',linewidth=.45,zorder=3)
    native=[np.where(detected&(z>=5),z,np.nan),np.where(detected&qvalid&(q>=.2-1e-6)&(z>=5),z,np.nan),ir]
    for ax,value,cmap,norm,title in zip(axes[:3],native,(render.DBZH_COLORS,render.DBZH_COLORS,'gray_r'),(render.DBZH_SCALE,render.DBZH_SCALE,Normalize(205,295)),('DBZH misurato, senza soglia QI','DBZH mostrato con QI >=0,2','IR 10.8: campionato sulla griglia radar')):
        im=ax.imshow(value,extent=extent,origin='upper',transform=MAP,interpolation='nearest',cmap=cmap,norm=norm)
        ax.set_title(title,fontsize=10)
        fig.colorbar(im,ax=ax,orientation='horizontal',fraction=.04,pad=.025,label='K' if ax is axes[2] else 'dBZ')
    h,w=fields['lower'].shape;coarse_extent=(extent[0],extent[0]+w*20000,extent[3]-h*20000,extent[3])
    for ax,key,title in zip(axes[3:],('lower','contextual','raw'),('20 km: frazione forte QI >=0,2','20 km: supporto misurato vicino agli ancoraggi','20 km: tutti i valori misurati >=45 dBZ')):
        im=ax.imshow(fields[key],extent=coarse_extent,origin='upper',transform=MAP,interpolation='nearest',cmap='YlOrRd',norm=fraction_norm)
        ax.set_title(title,fontsize=10)
        fig.colorbar(im,ax=ax,orientation='horizontal',fraction=.04,pad=.025,label='Frazione di area >=45 dBZ')
    fig.suptitle('04149 · confronto diagnostico per la supervisione regionale · 1 luglio 2022, 18 UTC',fontsize=14,y=.98)
    fig.text(.5,.035,'Supporto: dBZ originali, QI >0 e distanza <=10 km da echi forti QI >=0,2. QI non modificato; nessuna interpolazione radar.',ha='center',fontsize=9)
    fig.text(.5,.013,'Le frazioni sono diagnostiche, non etichette validate. Questo evento resta in revisione per possibile bright band.',ha='center',fontsize=9)
    fig.subplots_adjust(left=.025,right=.975,top=.92,bottom=.15,hspace=.30,wspace=.12)
    fig.savefig(OUT/'04149_confronto_supervisione_regionale.png',dpi=160);plt.close(fig)


def main():
    OUT.mkdir(exist_ok=True)
    r0,r1,c0,c1=radar.BOUNDS
    x,y=np.meshgrid((np.arange(c0,c1)+.5)*2000,-(np.arange(r0,r1)+.5)*2000)
    sx,sy=Transformer.from_crs(4326,render.OPERA_CRS,always_xy=True).transform(18.4563,54.3843)
    radius=np.hypot(x-sx,y-sy)/1000
    rows=[]
    with xr.open_zarr(ZARR,consolidated=False) as ds:
        mapping=satellite_mapping(ds,x,y)
        for minutes in (0,30,60,90,120):
            stamp=datetime(2022,7,1,17)+timedelta(minutes=minutes)
            z,q,detected,qvalid=radar.read(stamp)
            ir,btd=satellite_frame(ds,stamp,mapping)
            rows.append(collect_edges(z,q,detected,qvalid,ir,btd,radius,mapping))
            if minutes==60:
                fields=regional_fields(z,q,detected,qvalid)
                plot(z,q,detected,qvalid,ir,fields,(c0*2000,c1*2000,-r1*2000,-r0*2000))
                np.savez_compressed(OUT/'04149_regional_evidence.npz',**{key:value for key,value in fields.items() if isinstance(value,np.ndarray)})
            print(stamp.isoformat(),flush=True)
    joined={key:np.concatenate([row[key] for row in rows]) for key in rows[0]}
    result=summarize_edges(joined)
    result['regional_diagnostics']=dict(scale_km=20,area_per_cell_km2=400,
        strict_cells_fraction_ge10pct=int((fields['lower']>=.1).sum()),
        contextual_cells_fraction_ge10pct=int((fields['contextual']>=.1).sum()),
        raw_cells_fraction_ge10pct=int((fields['raw']>=.1).sum()),
        total_cells=int(fields['lower'].size),not_final_targets=True)
    result['timestamps']=['2022-07-01T17:00:00','2022-07-01T17:30:00','2022-07-01T18:00:00','2022-07-01T18:30:00','2022-07-01T19:00:00']
    result['training_or_manifest_changed']=False
    (OUT/'comparison_summary.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps(result),flush=True)


if __name__=='__main__':main()
