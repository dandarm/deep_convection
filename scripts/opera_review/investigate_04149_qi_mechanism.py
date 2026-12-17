"""Diagnostic only: radial QI structure and blind interpolation experiments.

Never writes corrected radar values or labels. Validation hides only genuinely
observed QI>=0.2 pixels; it cannot validate the true low-QI observations.
"""
from datetime import datetime, timedelta
import json
from pathlib import Path
import sys
import warnings

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from pyproj import Transformer
from scipy.interpolate import LinearNDInterpolator
from scipy.ndimage import median_filter
from scipy.spatial import cKDTree

BASE=Path(__file__).resolve().parent
sys.path.insert(0,str(BASE))
import audit_2022_area_duration as io
import render_event_full_domain as render

OUT=BASE/'area_duration_2022/coverage_and_radial_review_04149/qi_mechanism'
BOUNDS=(992,1143,1173,1324)


def read(stamp):
    path=render.radar_path('odyssey',stamp)
    zm,qm,zshape,qshape=io.metadata(str(path))
    rz=io.read_region(str(path),'dataset1/data1/data',BOUNDS,zshape)
    rq=io.read_region(str(path),'dataset2/data1/data',BOUNDS,qshape)
    detected=np.isfinite(rz)&(rz!=zm['nodata'])&(rz!=zm['undetect'])
    z=rz*zm['gain']+zm['offset']
    detected &= (z>=-100)&(z<=95)
    q=rq*qm['gain']+qm['offset']
    qvalid=np.isfinite(rq)&(rq!=qm['nodata'])&(rq!=qm['undetect'])&(q>=0)&(q<=1)
    io.chunk.cache_clear();io.payload.cache_clear()
    return z,q,detected,qvalid


def profile(value,mask,bin_id,nbins):
    count=np.bincount(bin_id[mask],minlength=nbins)[:nbins]
    total=np.bincount(bin_id[mask],weights=value[mask],minlength=nbins)[:nbins]
    return np.divide(total,count,out=np.full(nbins,np.nan),where=count>=5)


def interpolation_trials(z,q,detected,qvalid,radius,x,y,stamp):
    # Annuli are artificial held-out observations, never the real low-QI gaps.
    reliable=detected&qvalid&(q>=.2-1e-6)&(z>=5)&(radius<=140)&(radius>=10)
    xy=np.c_[x.ravel(),y.ravel()]
    results=[]
    for width in (2,4,8,16):
        for phase in (0,10,20):
            held=reliable&(((radius-phase)%30)<width)
            known=reliable&~held
            if held.sum()<20 or known.sum()<30:continue
            training=xy[known.ravel()];test=xy[held.ravel()]
            predicted=LinearNDInterpolator(training,10**(z[known]/10),fill_value=np.nan)(test)
            distance=cKDTree(training).query(test)[0]
            finite=np.isfinite(predicted)&(predicted>0)&(distance<=max(4,width))
            truth=z[held][finite];estimated=10*np.log10(predicted[finite])
            error=estimated-truth
            positive=truth>=45;detected_positive=estimated>=45
            tp=int(np.sum(positive&detected_positive));fp=int(np.sum(~positive&detected_positive));fn=int(np.sum(positive&~detected_positive))
            results.append(dict(timestamp_utc=stamp.isoformat(),width_km=width,phase_km=phase,
                                withheld=int(held.sum()),predicted=int(finite.sum()),
                                absolute_errors_dbz=np.abs(error).tolist(),signed_errors_dbz=error.tolist(),
                                tp=tp,fp=fp,fn=fn,actual_strong=int(positive.sum())))
    return results


def main():
    OUT.mkdir(exist_ok=True)
    r0,r1,c0,c1=BOUNDS
    x,y=np.meshgrid((np.arange(c0,c1)+.5)*2,-(np.arange(r0,r1)+.5)*2)
    sx,sy=Transformer.from_crs(4326,render.OPERA_CRS,always_xy=True).transform(18.4563,54.3843)
    x=x-sx/1000;y=y-sy/1000
    radius=np.hypot(x,y);radial_bin=(radius//2).astype(int)
    nbins=75;radial=np.arange(nbins)*2+1
    stamps=[datetime(2022,7,1)+timedelta(minutes=15*i) for i in range(96)]
    qprofiles=[];zprofiles=[];acceptance=[];arrays=[];trials=[];used=[]
    for i,stamp in enumerate(stamps):
        if not render.radar_path('odyssey',stamp).is_file():continue
        z,q,detected,qvalid=read(stamp)
        mask=detected&qvalid&(z>=5)&(radial_bin<nbins)
        qprofiles.append(profile(q,mask,radial_bin,nbins))
        zprofiles.append(profile(z,mask,radial_bin,nbins))
        acceptance.append(profile((q>=.2-1e-6).astype(float),mask,radial_bin,nbins))
        used.append(stamp.isoformat())
        arrays.append(np.where(mask,q,np.nan))
        if stamp in [datetime(2022,7,1,h) for h in (16,17,18,19,20)]:
            trials.extend(interpolation_trials(z,q,detected,qvalid,radius,x,y,stamp))
        if i%12==0:print(f'QI diagnostic {i+1}/96',flush=True)
    qp=np.asarray(qprofiles);zp=np.asarray(zprofiles);ap=np.asarray(acceptance)
    rows=[]
    for width in (2,4,8,16):
        group=[row for row in trials if row['width_km']==width]
        ae=np.concatenate([row['absolute_errors_dbz'] for row in group])
        se=np.concatenate([row['signed_errors_dbz'] for row in group])
        tp=sum(row['tp'] for row in group);fp=sum(row['fp'] for row in group);fn=sum(row['fn'] for row in group)
        rows.append(dict(width_km=width,withheld=sum(row['withheld'] for row in group),predicted=int(len(ae)),
                         mae_dbz=float(ae.mean()),p90_absolute_error_dbz=float(np.quantile(ae,.9)),
                         bias_dbz=float(se.mean()),strong_recall=tp/(tp+fn) if tp+fn else None,
                         strong_precision=tp/(tp+fp) if tp+fp else None,tp=tp,fp=fp,fn=fn))
    np.savez_compressed(OUT/'radial_profiles_20220701.npz',qi=qp,dbzh=zp,accepted=ap,radius_km=radial,
                        timestamps=np.asarray(used),native_qi=np.asarray(arrays),radius_grid_km=radius)
    report=dict(status='diagnostic_only',timestamps=used,blind_interpolation=rows,
                interpolation_method='Linear interpolation of linear Z over reliable QI>=0.2 echoes >=5 dBZ; no extrapolation; artificial annuli only',
                limits='One event, correlated pixels/times. Error on high-QI held-out pixels does not validate actual low-QI values or calibrate confidence. No corrected data or labels published.')
    (OUT/'diagnostic_summary.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    fig,axes=plt.subplots(3,1,figsize=(11,9),sharex=True)
    for ax,field,label,vmin,vmax,cmap in zip(axes,(qp,zp,ap*100),('QI medio','DBZH medio [dBZ]','Eco mantenuto a QI >=0,2 [%]'),(0,5,0),(.8,60,100),('viridis','YlGn','viridis')):
        im=ax.imshow(field,origin='lower',aspect='auto',extent=(0,150,0,24),vmin=vmin,vmax=vmax,cmap=cmap,interpolation='nearest')
        ax.set_ylabel('Ora UTC');fig.colorbar(im,ax=ax,pad=.015,label=label)
    axes[-1].set_xlabel('Distanza proiettata dal radar di Gdansk [km]')
    fig.suptitle('1 luglio 2022 · profili radiali sugli echi >=5 dBZ\nLe bande verticali indicano una struttura legata alla distanza dal sito',fontsize=13)
    fig.text(.5,.015,'Medie su azimut diversi: la meteorologia influenza il profilo. Il grafico non identifica da solo il filtro responsabile.',ha='center',fontsize=9)
    fig.tight_layout(rect=(0,.035,1,.93));fig.savefig(OUT/'profili_radiali_qi_20220701.png',dpi=160);plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(10,4))
    widths=[row['width_km'] for row in rows]
    axes[0].plot(widths,[row['mae_dbz'] for row in rows],'o-',label='Errore assoluto medio')
    axes[0].plot(widths,[row['p90_absolute_error_dbz'] for row in rows],'s--',label='90° percentile errore assoluto')
    axes[0].set_ylabel('Errore [dBZ]');axes[0].legend(fontsize=8)
    axes[1].plot(widths,[row['strong_recall'] for row in rows],'o-',label='Recall Z >=45 dBZ')
    axes[1].plot(widths,[row['strong_precision'] for row in rows],'s--',label='Precision Z >=45 dBZ')
    axes[1].set_ylim(0,1.03);axes[1].legend(fontsize=8)
    for ax in axes:ax.set_xlabel('Larghezza anello nascosto [km]');ax.grid(alpha=.2)
    fig.suptitle('Prova cieca su pixel QI >=0,2: interpolare gli anelli altera i nuclei intensi',fontsize=12)
    fig.text(.5,.015,'5 frame, un solo evento. Non e una validazione dei veri pixel a QI basso; nessun dato e stato corretto.',ha='center',fontsize=9)
    fig.tight_layout(rect=(0,.04,1,.92));fig.savefig(OUT/'validazione_interpolazione_anelli.png',dpi=160);plt.close(fig)
    print(json.dumps(rows),flush=True)


if __name__=='__main__':main()
