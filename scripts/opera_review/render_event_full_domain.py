"""Render an OPERA/SEVIRI event on the full common map at a uniform cadence."""

import argparse
import csv
import json
from datetime import datetime, timedelta
from pathlib import Path

import cartopy.crs as ccrs
import cartopy.feature as cfeature
import h5py
import matplotlib
matplotlib.use("Agg")
from matplotlib.animation import FFMpegWriter
from matplotlib.cm import ScalarMappable
from matplotlib.colors import LinearSegmentedColormap, Normalize, TwoSlopeNorm
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np
from pyproj import CRS, Transformer
import xarray as xr

ROOT = Path(r"E:\Datasets\Deep_convection")
BASE = ROOT / "processed/opera_event_screen_v2_qi050"
INDEX = BASE / "review_videos_20261121_131858/events.csv"
ZARR = ROOT / "processed/msg_seviri/rss_7ch_bt_emma_30N70N"
RSS_GLOBE = ccrs.Globe(semimajor_axis=6378169, inverse_flattening=295.488065897014)
RSS_MAP = ccrs.Geostationary(central_longitude=9.5, satellite_height=35785831, globe=RSS_GLOBE)
RSS_CRS = CRS.from_proj4(
    "+proj=geos +lon_0=9.5 +h=35785831 +a=6378169 +rf=295.488065897014 +units=m +no_defs"
)
OPERA_CRS = CRS.from_proj4(
    "+proj=laea +lat_0=55 +lon_0=10 +x_0=1950000 +y_0=-2100000 +datum=WGS84 +units=m"
)
BTD_COLORS = LinearSegmentedColormap.from_list("btd", ["#2166ac","#ffffff","#b2182b"], N=257)
DBZH_COLORS = LinearSegmentedColormap.from_list("radar", ["#006837","#31a354","#a8d52a","#ffea00"])
DBZH_COLORS.set_bad((0, 0, 0, 0))
BTD_SCALE = TwoSlopeNorm(vmin=-80,vcenter=0,vmax=20)
BTD_TICKS = [-80,-40,0,10,20]
DBZH_SCALE = Normalize(5, 65)
IR_SCALE = Normalize(205, 295)


def radar_path(era, timestamp):
    cirrus = era == "cirrus"
    folder = "opera_cirrus_15min" if cirrus else "opera"
    product = "DBZH" if cirrus else "DBZH_QIND"
    return ROOT / "raw" / folder / f"{timestamp:%Y/%m/%d}/OPERA/COMP/OPERA@{timestamp:%Y%m%dT%H%M}@0@{product}.h5"


def indices_on_radar(x, y, resolution):
    xx, yy = np.meshgrid(x, y)
    east, north = Transformer.from_crs(RSS_CRS, OPERA_CRS, always_xy=True).transform(xx, yy)
    shape = (4400, 3800) if resolution == 1000 else (2200, 1900)
    inside = (
        np.isfinite(east) & np.isfinite(north)
        & (east >= 0) & (east < shape[1] * resolution)
        & (north <= 0) & (north > -shape[0] * resolution)
    )
    return inside, np.floor(-north[inside] / resolution).astype(int), np.floor(east[inside] / resolution).astype(int)


def read_radar(path, cirrus, mappings, quality_min=.5, max_valid_dbz=95., quality_report=None):
    with h5py.File(path, "r") as f:
        field = f["dataset1/data1"]
        meta = (field if cirrus else f["dataset1"])["what"].attrs
        if meta["quantity"] != b"DBZH":
            raise ValueError(f"Unexpected radar quantity in {path}")
        quality = field["quality1"] if cirrus else f["dataset2"]
        qm = quality["what"].attrs
        if cirrus and quality["how"].attrs["task"] != b"pl.imgw.quality.qi_total":
            raise ValueError(f"Unexpected CIRRUS quality field in {path}")
        if not cirrus and qm["quantity"] != b"QIND":
            raise ValueError(f"Unexpected ODYSSEY quality field in {path}")
        dbzh_grid = field["data"][:]
        qi_grid = quality["data" if cirrus else "data1/data"][:]
        decoded_z = dbzh_grid * meta["gain"] + meta["offset"]
        detected = (np.isfinite(dbzh_grid) & (dbzh_grid != meta["nodata"])
                    & (dbzh_grid != meta["undetect"]))
        out_of_range = detected & (~np.isfinite(decoded_z) | (decoded_z > max_valid_dbz))
        if quality_report is not None:
            inside, row, col = mappings[-1]
            unique = np.unique(row * dbzh_grid.shape[1] + col)
            zr, qr = dbzh_grid.ravel()[unique], qi_grid.ravel()[unique]
            dz = decoded_z.ravel()[unique]
            dq = qr * qm["gain"] + qm["offset"]
            echo = detected.ravel()[unique] & (dz >= 5) & (dz <= max_valid_dbz)
            good_q = np.isfinite(qr) & (qr != qm["nodata"])
            if "undetect" in qm:
                good_q &= qr != qm["undetect"]
            good_q &= (dq >= quality_min - 1e-6) & (dq <= 1)
            quality_report[str(path)] = dict(
                out_of_range_native_pixels_full_grid=int(out_of_range.sum()),
                out_of_range_native_pixels_crop=int(out_of_range.ravel()[unique].sum()),
                distinct_native_pixels_sampled_in_crop=int(len(unique)),
                crop_echo_ge5_in_range=int(echo.sum()),
                crop_echo_ge5_after_qi=int((echo & good_q).sum()),
            )
        layers = []
        for inside, row, col in mappings:
            z, q = dbzh_grid[row, col], qi_grid[row, col]
            valid = np.isfinite(z) & (z != meta["nodata"]) & (z != meta["undetect"])
            valid &= np.isfinite(q) & (q != qm["nodata"])
            if "undetect" in qm:
                valid &= q != qm["undetect"]
            q = q*qm["gain"] + qm["offset"]
            z = z*meta["gain"] + meta["offset"]
            valid &= (q >= quality_min - 1e-6) & (q <= 1) & (z >= 5) & (z <= max_valid_dbz)
            result = np.full(inside.shape, np.nan, dtype=np.float32)
            result[inside] = np.where(valid, z, np.nan)
            layers.append(result)
    return layers


def read_channels(ds, index):
    wv, ir = [
        ds.seviri.sel(channel=channel).isel(time=index).transpose("y","x").values
        for channel in ("WV_062","IR_108")
    ]
    return wv - ir, ir


def check_grid(axis):
    diffs = np.diff(axis)
    if not (len(diffs) and (np.all(diffs > 0) or np.all(diffs < 0))):
        raise ValueError("SEVIRI axis is not strictly monotonic")
    return abs(float(np.median(diffs))) / 2


def event_crop(event, x, y, count, dx, dy):
    east, north = Transformer.from_crs(4326, RSS_CRS, always_xy=True).transform(
        float(event["longitude"]), float(event["latitude"])
    )
    if not (x[0]-dx <= east <= x[-1]+dx and y[-1]-dy <= north <= y[0]+dy):
        raise ValueError("Event centre is outside the SEVIRI grid")
    if count > min(len(x),len(y)):
        raise ValueError("Crop exceeds the SEVIRI grid")
    left = int(np.clip(np.abs(x-east).argmin()-count//2,0,len(x)-count))
    top = int(np.clip(np.abs(y-north).argmin()-count//2,0,len(y)-count))
    return (
        (slice(top,top+count),slice(left,left+count)),
        (x[left]-dx,x[left+count-1]+dx,y[top+count-1]-dy,y[top]+dy),
    )


def crop_radar_mapping(extent, resolution):
    """Use a dense display grid so the detailed overlay retains radar structure."""
    x0,x1,y0,y1 = extent
    nx = max(1,int(np.ceil((x1-x0)/(resolution/2))))
    ny = max(1,int(np.ceil((y1-y0)/(resolution/2))))
    x = x0 + (np.arange(nx)+.5)*(x1-x0)/nx
    y = y1 - (np.arange(ny)+.5)*(y1-y0)/ny
    return indices_on_radar(x,y,resolution)


def map_context(ax, extent, borders=True):
    ax.set_extent(extent,crs=RSS_MAP)
    ax.coastlines(resolution="50m",color="#202936",linewidth=.6,zorder=3)
    if borders:
        ax.add_feature(cfeature.BORDERS.with_scale("50m"),edgecolor="#374151",
                       facecolor="none",linewidth=.35,zorder=3)


def layer(ax, field, extent, cmap, scale, alpha=1):
    return ax.imshow(np.ma.masked_invalid(field),cmap=cmap,norm=scale,extent=extent,
                     origin="upper",transform=RSS_MAP,interpolation="nearest",alpha=alpha)


def detail_figure(diff, ir, radar, detail_radar, extent, crop, crop_extent, quality_min=.5):
    fig = plt.figure(figsize=(13.5,10))
    grid = fig.add_gridspec(3,3,height_ratios=(1.26,1,.043),left=.04,right=.96,
                            top=.953,bottom=.076,wspace=.14,hspace=.12)
    top = fig.add_subplot(grid[0,:],projection=RSS_MAP)
    middle = [fig.add_subplot(grid[1,i],projection=RSS_MAP) for i in range(3)]
    top_diff = layer(top,diff,extent,BTD_COLORS,BTD_SCALE)
    top_radar = layer(top,radar,extent,DBZH_COLORS,DBZH_SCALE)
    map_context(top,extent)
    x0,x1,y0,y1 = crop_extent
    for color,width in (("#18212e",3.5),("white",1.6)):
        top.add_patch(Rectangle((x0,y0),x1-x0,y1-y0,facecolor="none",edgecolor=color,
                                linewidth=width,transform=RSS_MAP,zorder=5))
    left, centre, right = middle
    left_diff = layer(left,diff[crop],crop_extent,BTD_COLORS,BTD_SCALE)
    centre_ir = layer(centre,ir[crop],crop_extent,"gray_r",IR_SCALE)
    centre_radar = layer(centre,detail_radar,crop_extent,DBZH_COLORS,DBZH_SCALE)
    right.set_facecolor("#f4f4f4")
    right_diff = layer(right,diff[crop],crop_extent,BTD_COLORS,BTD_SCALE,alpha=.5)
    right_radar = layer(right,detail_radar,crop_extent,DBZH_COLORS,DBZH_SCALE,alpha=.5)
    for ax,title in zip(middle,("WV 6.2 − IR 10.8 · griglia nativa",
                                "DBZH su IR 10.8 in grigio",
                                "WV − IR + DBZH · α 0,50 per strato")):
        map_context(ax,crop_extent,borders=False)
        ax.set_title(title,fontsize=11,pad=8)
    scales = (
        (BTD_COLORS,BTD_SCALE,BTD_TICKS,"WV 6.2 − IR 10.8 [K]"),
        ("gray_r",IR_SCALE,[205,235,265,295],"IR 10.8 [K]"),
        (DBZH_COLORS,DBZH_SCALE,[5,20,35,50,65],
         "OPERA DBZH [dBZ]  ·  QI ≥ " + f"{quality_min:.2f}".replace(".", ",")),
    )
    for i,(cmap,norm,ticks,label) in enumerate(scales):
        bar = fig.colorbar(ScalarMappable(norm=norm,cmap=cmap),cax=fig.add_subplot(grid[2,i]),
                           orientation="horizontal",ticks=ticks)
        bar.set_label(label,fontsize=10)
        bar.ax.tick_params(labelsize=9)
    return fig,(top_diff,top_radar,left_diff,centre_ir,centre_radar,right_diff,right_radar)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--event-id", required=True)
    parser.add_argument("--index", type=Path, default=INDEX)
    parser.add_argument("--seviri-root", type=Path, default=ZARR)
    parser.add_argument("--cadence", type=int, choices=(5,15), default=15)
    parser.add_argument("--before-minutes",type=int,default=45)
    parser.add_argument("--after-minutes",type=int,default=45)
    parser.add_argument("--start",type=datetime.fromisoformat,help="Explicit first UTC timestamp")
    parser.add_argument("--end",type=datetime.fromisoformat,help="Explicit last UTC timestamp, inclusive")
    parser.add_argument("--layout", choices=("detail","full"), default="detail")
    parser.add_argument("--crop-pixels", type=int, default=96,
                        help="Side of crop in native SEVIRI pixels")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--qind-min", type=float, default=.5)
    parser.add_argument("--max-valid-dbz", type=float, default=95.,
                        help="Diagnostic upper validity limit; higher encoded values are masked, not clipped")
    parser.add_argument("--check", action="store_true", help="Verify the input slots and decode the centre frame without saving a video")
    args = parser.parse_args()
    if (args.before_minutes < 0 or args.after_minutes < 0
            or args.before_minutes % args.cadence or args.after_minutes % args.cadence):
        parser.error("Window lengths must be nonnegative multiples of the selected cadence")
    if args.crop_pixels < 2:
        parser.error("--crop-pixels must be at least 2")
    if not np.isfinite(args.qind_min) or not 0 <= args.qind_min <= 1:
        parser.error("--qind-min must be between zero and one")
    if not np.isfinite(args.max_valid_dbz) or args.max_valid_dbz <= 65:
        parser.error("--max-valid-dbz must be finite and greater than the displayed scale maximum")
    if not args.check and args.output is None:
        parser.error("--output is required for rendering")
    with args.index.open(newline="", encoding="utf-8") as f:
        event = next((row for row in csv.DictReader(f) if row["event_id"] == args.event_id), None)
    if event is None:
        parser.error(f"Unknown event: {args.event_id}")
    cirrus = event["era"] == "cirrus"
    if not cirrus and args.cadence == 5:
        parser.error("ODYSSEY radar has 15-minute observations")
    anchor = datetime.fromisoformat(event["timestamp_utc"])
    if (args.start is None)!=(args.end is None):
        parser.error("--start and --end must be used together")
    if args.start is not None:
        duration=(args.end-args.start).total_seconds()
        if duration<0 or duration%(args.cadence*60):
            parser.error("Explicit window must have a nonnegative duration aligned to the cadence")
        timestamps=[args.start+timedelta(minutes=k*args.cadence)
                    for k in range(int(duration//(args.cadence*60))+1)]
    else:
        timestamps = [anchor+timedelta(minutes=k)
                      for k in range(-args.before_minutes,args.after_minutes+1,args.cadence)]
    stores = {}
    selected = {}
    paths = {}
    absent_radar, absent_seviri = [], []
    try:
        for t in timestamps:
            path = radar_path(event["era"],t)
            if path.is_file():
                paths[t] = path
            else:
                absent_radar.append(t.isoformat())
            day = t.date()
            if day not in stores:
                store = args.seviri_root / f"{t:%Y}" / f"{t:%Y%m%d}.zarr"
                stores[day] = xr.open_zarr(store, consolidated=True, chunks=None) if store.is_dir() else None
            ds = stores[day]
            where = np.flatnonzero(ds.time.values == np.datetime64(t,"ns")) if ds is not None else []
            if len(where) == 1:
                selected[t] = ds, int(where[0])
            else:
                absent_seviri.append(t.isoformat())
        if absent_radar or absent_seviri:
            raise SystemExit(f"Finestre incomplete: radar {len(absent_radar)}/{len(timestamps)} mancanti, "
                             f"SEVIRI {len(absent_seviri)}/{len(timestamps)} mancanti")
        first = selected[timestamps[0]][0]
        x, y = first.x.values, first.y.values
        dx, dy = check_grid(x), check_grid(y)
        for ds in stores.values():
            if not np.array_equal(ds.x.values,x) or not np.array_equal(ds.y.values,y):
                raise ValueError("SEVIRI coordinates change within the clip")
        y_order = slice(None) if y[0] > y[-1] else slice(None,None,-1)
        x_order = slice(None) if x[0] < x[-1] else slice(None,None,-1)
        resolution = 1000 if cirrus else 2000
        mappings = [indices_on_radar(x[x_order],y[y_order],resolution)]
        extent = (float(x.min()-dx),float(x.max()+dx),float(y.min()-dy),float(y.max()+dy))
        detail = args.layout == "detail"
        if detail:
            crop,crop_extent = event_crop(event,x[x_order],y[y_order],args.crop_pixels,dx,dy)
            mappings.append(crop_radar_mapping(crop_extent,resolution))

        quality_report = {}
        def frame(t):
            ds, i = selected[t]
            diff,ir = read_channels(ds,i)
            echoes = read_radar(paths[t],cirrus,mappings,args.qind_min,args.max_valid_dbz,quality_report)
            return diff[y_order,x_order],ir[y_order,x_order],echoes

        initial_time=anchor if anchor in selected else timestamps[len(timestamps)//2]
        diff,ir,echoes = frame(initial_time)

        if args.check:
            print(f"verified frames={len(timestamps)} cadence_minutes={args.cadence} "
                  f"full_domain_shape={diff.shape} finite_BTD={np.isfinite(diff).sum()} "
                  f"radar_echo_pixels={np.isfinite(echoes[0]).sum()}")
            if detail:
                print(f"crop={diff[crop].shape} detailed_echo_pixels={np.isfinite(echoes[1]).sum()}")
            return

        if detail:
            fig,artists = detail_figure(diff,ir,*echoes,extent,crop,crop_extent,args.qind_min)
        else:
            fig, ax = plt.subplots(figsize=(12,8), layout="constrained", subplot_kw={"projection":RSS_MAP})
            btd_artist = layer(ax,diff,extent,BTD_COLORS,BTD_SCALE)
            radar_artist = layer(ax,echoes[0],extent,DBZH_COLORS,DBZH_SCALE)
            map_context(ax,extent)
            fig.colorbar(btd_artist,ax=ax,shrink=.72,pad=.025,ticks=BTD_TICKS,label="WV 6.2 − IR 10.8 [K]")
            fig.colorbar(radar_artist,ax=ax,shrink=.72,pad=.018,
                         label="OPERA DBZH [dBZ] · QI ≥ " + f"{args.qind_min:.2f}".replace(".", ","))
            artists = (btd_artist,radar_artist)
        title = fig.suptitle("",y=.982)
        args.output.parent.mkdir(parents=True,exist_ok=True)
        temp = args.output.with_suffix(".part.mp4")
        writer = FFMpegWriter(fps=2,codec="libx264",extra_args=["-pix_fmt","yuv420p","-movflags","+faststart"])
        try:
            with writer.saving(fig,str(temp),dpi=120):
                for t in timestamps:
                    diff,ir,echoes = frame(t)
                    fields = [diff,echoes[0]]
                    if detail:
                        fields.extend([diff[crop],ir[crop],echoes[1],diff[crop],echoes[1]])
                    for artist,field in zip(artists,fields):
                        artist.set_data(np.ma.masked_invalid(field))
                    note = " · selezione da rivalutare" if event.get("requires_selection_recheck") == "1" else ""
                    title.set_text(f"{args.event_id}  ·  {event['era'].upper()}  ·  {t:%Y-%m-%d %H:%M} UTC{note}")
                    writer.grab_frame()
            temp.replace(args.output)
            report_path = args.output.with_suffix(".quality.json")
            report_temp = report_path.with_suffix(".tmp")
            report_temp.write_text(json.dumps(dict(
                event_id=args.event_id, quality_min_inclusive=args.qind_min,
                maximum_valid_dbz=args.max_valid_dbz, smoothing="none",
                frames=len(timestamps),
                requires_selection_recheck=event.get("requires_selection_recheck") == "1",
                frame_quality=quality_report,
            ), indent=2), encoding="utf-8")
            report_temp.replace(report_path)
        finally:
            plt.close(fig)
    finally:
        for ds in stores.values():
            if ds is not None:
                ds.close()


if __name__ == "__main__":
    main()

