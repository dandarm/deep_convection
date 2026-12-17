"""Dense radar-intensity proxy masks: overlap Gaussian kernels, no coarse blocks.

Diagnostic candidate target, not a validated convection classifier. QI is kept
as separate metadata, never multiplied into target values. No source values,
existing masks, training manifests, or probe implementations are changed.
"""
from datetime import datetime
import hashlib
import json
from pathlib import Path
import sys

import cartopy.crs as ccrs
import h5py
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, LinearSegmentedColormap, Normalize, BoundaryNorm
from matplotlib.patches import Patch
import numpy as np
from scipy.ndimage import gaussian_filter, binary_closing, binary_propagation, distance_transform_edt
import torch
from torch.nn import functional as F
import xarray as xr

BASE=Path(__file__).resolve().parent
sys.path.insert(0,str(BASE))
import audit_2022_area_duration as io
import render_event_full_domain as renderer
import prototype_regional_radar_supervision as satellite

OUT=BASE/'area_duration_2022/coverage_and_radial_review_04149/soft_mask_prototype'
BOUNDS=(992,1143,1173,1324)
SIGMAS_KM=(3.,5.,8.)
CELL_KM=2.
HALO=20
MAP=ccrs.LambertAzimuthalEqualArea(central_longitude=10,central_latitude=55,false_easting=1950000,false_northing=-2100000)
SOFT_COLORS=LinearSegmentedColormap.from_list('soft_echo',['#ffffff','#e0f1bd','#8dce7c','#2e9c68','#005a39']).with_extremes(bad='#c9ced4')


def intensity_membership(dbzh,low=40.,high=50.):
    """Smoothstep membership: 0 below low, 0.5 midway, 1 above high dBZ."""
    if not np.isfinite([low,high]).all() or high<=low:
        raise ValueError('Require finite low < high')
    x=np.clip((np.asarray(dbzh,dtype=float)-low)/(high-low),0,1)
    return x*x*(3-2*x)


def dense_soft_mask(dbzh,observed,qi,qi_valid,*,sigma_km=5.,cell_km=2.,minimum_coverage=.95):
    """Spatial normalized convolution. Actual missing centres remain missing.

    Validity here means calculation support, not certified radar truth.
    QI is deliberately absent from membership and observation-coverage masks.
    """
    if sigma_km<=0 or cell_km<=0 or not 0<minimum_coverage<=1:
        raise ValueError('Invalid scale or coverage')
    if not(dbzh.shape==observed.shape==qi.shape==qi_valid.shape):
        raise ValueError('Shape mismatch')
    observed=np.asarray(observed,dtype=bool)&np.isfinite(dbzh)
    sigma=sigma_km/cell_km
    def filt(field):return gaussian_filter(field.astype(float),sigma=sigma,truncate=4.,mode='constant',cval=0.)
    coverage=filt(observed)
    numerator=filt(np.where(observed,intensity_membership(dbzh),0.))
    target=np.divide(numerator,coverage,out=np.full(dbzh.shape,np.nan),where=coverage>0)
    usable=observed&(coverage>=minimum_coverage-1e-12)
    target=np.where(usable,np.clip(target,0,1),np.nan)
    qmask=observed&qi_valid&np.isfinite(qi)&(qi>=0)&(qi<=1)
    qcoverage=filt(qmask)
    qlocal=np.divide(filt(np.where(qmask,qi,0.)),qcoverage,out=np.full(qi.shape,np.nan),where=qcoverage>0)
    return dict(target=target,calculation_support=usable,observed_coverage=coverage,local_qi=qlocal,qi_support=qcoverage)


def masked_soft_bce(logits,target,valid,confidence=None):
    """Prototype loss for a future separate radar head; not the CMA/CT/RDT loss."""
    if logits.shape!=target.shape or valid.shape!=logits.shape:
        raise ValueError('Shape mismatch')
    if not valid.any():return logits.sum()*0.
    truth=target[valid].float();prediction=logits[valid].float()
    if not torch.isfinite(truth).all() or ((truth<0)|(truth>1)).any():
        raise ValueError('Invalid soft target')
    weight=torch.ones_like(truth) if confidence is None else confidence[valid].float()
    if not torch.isfinite(weight).all() or (weight<0).any():raise ValueError('Invalid confidence')
    if weight.sum()<=0:return logits.sum()*0.
    return (F.binary_cross_entropy_with_logits(prediction,truth,reduction='none')*weight).sum()/weight.sum()


def envelope_soft_mask(dbzh,observed,*,low_dbz=40.,seed_dbz=50.,closing_km=4.,edge_sigma_km=4.,cell_km=2.):
    """Exploratory contiguous region, with hysteresis and a soft spatial edge.

    This defines a region containing intense echoes, not reconstructed dBZ.
    Closing deliberately ignores small gaps. Real missing centres stay unknown.
    A source artifact may seed a false region: independent QC remains necessary.
    """
    if seed_dbz<=low_dbz or edge_sigma_km<=0 or closing_km<0 or cell_km<=0:
        raise ValueError('Invalid envelope parameters')
    observed=np.asarray(observed,dtype=bool)&np.isfinite(dbzh)
    support=observed&(dbzh>=low_dbz)
    seeds=observed&(dbzh>=seed_dbz)
    n=int(np.ceil(closing_km/cell_km));yy,xx=np.mgrid[-n:n+1,-n:n+1]
    disk=(xx*cell_km)**2+(yy*cell_km)**2<=closing_km**2
    closed=(binary_closing(support,structure=disk)|support)&observed
    region=binary_propagation(seeds,mask=closed) if seeds.any() else np.zeros(support.shape,dtype=bool)
    def filt(field):return gaussian_filter(field.astype(float),sigma=edge_sigma_km/cell_km,truncate=4,mode='constant',cval=0)
    coverage=filt(observed)
    score=np.divide(filt(region),coverage,out=np.zeros(dbzh.shape,dtype=float),where=coverage>0)
    valid=observed&(coverage>=.95-1e-12)
    return dict(target=np.where(valid,score,np.nan),region=region,calculation_support=valid,
                support=support,seeds=seeds,observed_coverage=coverage)


def envelope_figure(z,observed,undetect,ir,field,extent,stamp):
    fig,axes=plt.subplots(1,3,figsize=(14,5),subplot_kw=dict(projection=MAP))
    for ax in axes:context(ax,extent)
    raw=np.where(observed&~undetect&(z>=5),z,np.nan)
    im=axes[0].imshow(raw,extent=extent,origin='upper',transform=MAP,interpolation='nearest',cmap=renderer.DBZH_COLORS,norm=renderer.DBZH_SCALE)
    axes[0].set_title('DBZH misurato, senza taglio QI',fontsize=10)
    fig.colorbar(im,ax=axes[0],orientation='horizontal',pad=.025,fraction=.045,label='dBZ')
    im=axes[1].imshow(field['target'],extent=extent,origin='upper',transform=MAP,interpolation='nearest',cmap=SOFT_COLORS,vmin=0,vmax=1)
    axes[1].set_title('Inviluppo contiguo con bordo sfumato',fontsize=10)
    fig.colorbar(im,ax=axes[1],orientation='horizontal',pad=.025,fraction=.045,label='Score di appartenenza alla regione')
    im=axes[2].imshow(ir,extent=extent,origin='upper',transform=MAP,interpolation='nearest',cmap='gray_r',vmin=205,vmax=295)
    axes[2].set_title('IR 10.8 + contorno score =0,5',fontsize=10)
    yy=extent[3]-(np.arange(z.shape[0])+.5)*2000
    xx=extent[0]+(np.arange(z.shape[1])+.5)*2000
    if np.nanmax(field['target'])>.5:
        axes[2].contour(xx,yy,field['target'],levels=[.5],colors=['#b32272'],linewidths=1.05,transform=MAP,zorder=6)
    fig.colorbar(im,ax=axes[2],orientation='horizontal',pad=.025,fraction=.045,label='K')
    fig.suptitle(f'04149 · {stamp:%d/%m/%Y %H:%M} UTC · esempio di maschera continua candidata',fontsize=13,y=.98)
    fig.text(.5,.057,'Nuclei >=50 dBZ, supporto >=40 dBZ; chiusura raggio 4 km, sfumatura gaussiana sigma 4 km. QI separato, nessun blocco da 20 km.',ha='center',fontsize=8.8)
    fig.text(.5,.018,'Prototipo non validato come convezione: lo smoothing non elimina un eco spurio o una bright band. Nessun dBZ modificato.',ha='center',fontsize=8.8)
    fig.subplots_adjust(left=.025,right=.975,top=.88,bottom=.21,wspace=.12)
    fig.savefig(OUT/f'04149_inviluppo_continuo_{stamp:%H%M}.png',dpi=160);plt.close(fig)


def read_with_halo(stamp):
    r0,r1,c0,c1=BOUNDS
    bounds=(r0-HALO,r1+HALO,c0-HALO,c1+HALO)
    path=renderer.radar_path('odyssey',stamp)
    zm,qm,zshape,qshape=io.metadata(str(path))
    rz=io.read_region(str(path),'dataset1/data1/data',bounds,zshape)
    rq=io.read_region(str(path),'dataset2/data1/data',bounds,qshape)
    missing=~np.isfinite(rz)|(rz==zm['nodata'])
    undetect=(rz==zm['undetect'])&~missing
    z=rz*zm['gain']+zm['offset']
    anomalous=~missing&~undetect&((z>95)|(z < -100)|~np.isfinite(z))
    observed=~missing&~anomalous
    # Product-level UNDETECT gives zero echo membership, not a substituted dBZ.
    membership_dbzh=np.where(undetect,-100.,z)
    q=rq*qm['gain']+qm['offset']
    qvalid=np.isfinite(rq)&(rq!=qm['nodata'])&(rq!=qm['undetect'])&(q>=0)&(q<=1)
    io.chunk.cache_clear();io.payload.cache_clear()
    return z,membership_dbzh,observed,undetect,q,qvalid,path


def context(ax,extent):
    ax.set_extent(extent,crs=MAP)
    ax.coastlines(resolution='50m',color='#28343e',linewidth=.5,zorder=5)


def make_figure(z,observed,undetect,q,qvalid,ir,results,extent,stamp):
    fig,axes=plt.subplots(2,3,figsize=(13.2,10.1),subplot_kw=dict(projection=MAP))
    axes=axes.ravel()
    for ax in axes:context(ax,extent)
    raw=np.where(observed&~undetect&(z>=5),z,np.nan)
    im=axes[0].imshow(raw,extent=extent,transform=MAP,origin='upper',interpolation='nearest',cmap=renderer.DBZH_COLORS,norm=renderer.DBZH_SCALE)
    axes[0].set_title('DBZH misurato · nessuna soglia QI',fontsize=10)
    fig.colorbar(im,ax=axes[0],orientation='horizontal',pad=.025,fraction=.045,label='dBZ')
    strict_valid=observed&(undetect|(qvalid&(q>=.2-1e-6)))
    strict=np.where(strict_valid,(~undetect&(z>=45)).astype(float),np.nan)
    hard_cmap=ListedColormap(['#ffffff','#087b48']).with_extremes(bad='#c9ced4')
    im=axes[1].imshow(strict,extent=extent,transform=MAP,origin='upper',interpolation='nearest',cmap=hard_cmap,norm=BoundaryNorm([-.5,.5,1.5],2))
    axes[1].set_title('Soglia Z >=45 dBZ e QI >=0,2',fontsize=10)
    axes[1].legend(handles=[Patch(facecolor='#087b48',label='Eco forte accettato'),Patch(facecolor='#c9ced4',label='QI basso/assente o dato mancante')],loc='lower left',fontsize=8,framealpha=.95)
    im=axes[2].imshow(ir,extent=extent,transform=MAP,origin='upper',interpolation='nearest',cmap='gray_r',vmin=205,vmax=295)
    axes[2].set_title('IR 10.8 · contorno score radar =0,5',fontsize=10)
    yy=np.linspace(extent[3],extent[2],z.shape[0],endpoint=False)-1000
    xx=np.linspace(extent[0],extent[1],z.shape[1],endpoint=False)+1000
    if np.nanmax(results[5.]['target'])>.5:
        axes[2].contour(xx,yy,results[5.]['target'],levels=[.5],colors=['#b32272'],linewidths=1.1,transform=MAP,zorder=6)
    fig.colorbar(im,ax=axes[2],orientation='horizontal',pad=.025,fraction=.045,label='K')
    for ax,sigma in zip(axes[3:],SIGMAS_KM):
        im=ax.imshow(results[sigma]['target'],extent=extent,transform=MAP,origin='upper',interpolation='nearest',cmap=SOFT_COLORS,vmin=0,vmax=1)
        ax.set_title(f'Maschera continua · sigma {sigma:g} km (FWHM {2.35482*sigma:.1f} km)',fontsize=10)
        fig.colorbar(im,ax=ax,orientation='horizontal',pad=.025,fraction=.045,ticks=[0,.25,.5,.75,1],label='Score di appartenenza all’eco intenso')
    fig.suptitle(f'04149 · {stamp:%d/%m/%Y %H:%M} UTC · maschere sfumate sulla griglia radar nativa',fontsize=13.5,y=.98)
    fig.text(.5,.042,'Transizione dBZ 40–50 + filtro gaussiano sovrapposto: nessun blocco disgiunto, nessuna soglia QI nelle maschere sfumate.',ha='center',fontsize=9)
    fig.text(.5,.017,'Grigio: supporto di calcolo insufficiente. Score non calibrato come probabilita di convezione; 04149 resta in revisione.',ha='center',fontsize=9)
    fig.subplots_adjust(left=.025,right=.975,top=.92,bottom=.14,hspace=.23,wspace=.12)
    fig.savefig(OUT/f'04149_maschere_continue_{stamp:%H%M}.png',dpi=160);plt.close(fig)


def main():
    OUT.mkdir(exist_ok=True)
    r0,r1,c0,c1=BOUNDS
    extent=(c0*2000,c1*2000,-r1*2000,-r0*2000)
    x,y=np.meshgrid((np.arange(c0,c1)+.5)*2000,-(np.arange(r0,r1)+.5)*2000)
    crop=np.s_[HALO:-HALO,HALO:-HALO]
    summaries=[]
    with xr.open_zarr(satellite.ZARR,consolidated=False) as ds:
        mapping=satellite.satellite_mapping(ds,x,y)
        for hour in (17,18,19):
            stamp=datetime(2022,7,1,hour)
            z,mz,obs,und,q,qvalid,path=read_with_halo(stamp)
            original_hash=hashlib.sha256(z.tobytes()+q.tobytes()).hexdigest()
            results={}
            for sigma in SIGMAS_KM:
                field=dense_soft_mask(mz,obs,q,qvalid,sigma_km=sigma,cell_km=CELL_KM)
                results[sigma]={key:value[crop] for key,value in field.items()}
            ir,_=satellite.satellite_frame(ds,stamp,mapping)
            make_figure(z[crop],obs[crop],und[crop],q[crop],qvalid[crop],ir,results,extent,stamp)
            envelope={key:value[crop] for key,value in envelope_soft_mask(mz,obs).items()}
            envelope_figure(z[crop],obs[crop],und[crop],ir,envelope,extent,stamp)
            np.savez_compressed(OUT/f'04149_soft_evidence_{hour:02d}00.npz',
                **{f'{key}_sigma{sigma:g}km':value for sigma,field in results.items() for key,value in field.items()},
                **{f'envelope_{key}':value for key,value in envelope.items()},
                dbzh=z[crop],qind=q[crop],observed=obs[crop],undetect=und[crop])
            assert hashlib.sha256(z.tobytes()+q.tobytes()).hexdigest()==original_hash
            summaries.append(dict(timestamp_utc=stamp.isoformat(),source=str(path),
                cells_above_score_half={str(s):int(np.nansum(results[s]['target']>=.5)) for s in SIGMAS_KM},
                raw_echo_ge45_km2=int((obs[crop]&~und[crop]&(z[crop]>=45)).sum())*4,
                strict_qi_ge02_echo_ge45_km2=int((obs[crop]&~und[crop]&qvalid[crop]&(q[crop]>=.2-1e-6)&(z[crop]>=45)).sum())*4))
    report=dict(status='diagnostic_candidate_only',membership_dbz=[40,50],sigma_km=SIGMAS_KM,
        gaussian_truncate_sigma=4,halo_native_pixels=HALO,minimum_observed_neighbourhood_coverage=.95,
        target_uses_qi=False,raw_radar_modified=False,disjoint_coarse_blocks=False,
        missing_centres_preserved=True,training_or_manifest_changed=False,frames=summaries,
        envelope_candidate=dict(low_dbz=40,seed_dbz=50,closing_radius_km=4,edge_gaussian_sigma_km=4,
                                note='Hysteresis region plus closing and overlapping Gaussian softening, not a retrieval.'),
        interpretation='Smoothed degree of membership in an intense-radar-echo region, not calibrated probability or independently validated convection.',
        further_checks=['Known persistent artifacts and bright band require independent assessment.',
                        'Evaluate scale on held-out dates and radar sites; source QI remains separate metadata.',
                        'Existing probe_loss rejects fractional CMA labels: use a dedicated radar loss and head, preserving old CM/CT/RDT runs.',
                        'Supervise actual radar timestamps only; do not repeat/interpolate labels into missing times.'])
    (OUT/'soft_mask_summary.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(json.dumps(report),flush=True)


if __name__=='__main__':main()
