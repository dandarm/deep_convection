"""Render native 2 km OPERA composites alongside co-located SEVIRI for the v1 gallery."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr
from PIL import Image
from pyproj import CRS, Transformer

from emma_gpm.opera_dataset import (
    OPERA_CELL_M, OPERA_LAEA_PROJ4, precompute_crop_opera_subgrid, read_opera_h5,
)
from emma_gpm.seviri_clips import SeviriZarrClipReader

SCALES = {
    "dbz": ([-32, 0, 10, 20, 30, 40, 50, 60, 75, 96],
            ["34435c", "426899", "38a6ce", "29c7a6", "96d663", "ffe253",
             "ff793d", "de285d", "c681ea", "fff0ff"]),
    "qi": ([0, .2, .5, 1], ["9d402e", "ffac57", "8bd5cf", "18648f"]),
    "ir": ([195, 220, 245, 270, 295], ["ffffff", "dbebf2", "8697b0", "354259", "0e1520"]),
    "btd": ([-25, -12, -6, -2, 0, 4], ["101927", "244e84", "6bbad4", "f9f4dc", "ff9947", "c62954"]),
}


def save_field(path, values, name, undetect=None):
    levels, colors = SCALES[name]
    rgb = np.array([list(bytes.fromhex(c)) for c in colors])
    pixels = np.stack([np.interp(values, levels, col) for col in rgb.T], axis=-1)
    pixels[~np.isfinite(values)] = (15, 20, 30)
    if undetect is not None:
        pixels[undetect] = (203, 212, 221)
    Image.fromarray(pixels.astype(np.uint8)).save(path, compress_level=2)


def native_grid(x, y, wkt):
    """Keep OPERA pixels untouched. Only SEVIRI is sampled onto OPERA cell centres."""
    bounds = precompute_crop_opera_subgrid(x, y, wkt, subgrid=3, halo_px=0)["bounds"]
    r0, r1, c0, c1 = bounds
    rows, cols = np.mgrid[r0:r1, c0:c1]
    tr = Transformer.from_crs(CRS.from_proj4(OPERA_LAEA_PROJ4), wkt, always_xy=True)
    sx, sy = tr.transform((cols + .5) * OPERA_CELL_M, -(rows + .5) * OPERA_CELL_M)
    ix = np.rint((sx - x[0]) / (x[1] - x[0]))
    iy = np.rint((sy - y[0]) / (y[1] - y[0]))
    inside = (ix >= 0) & (ix < len(x)) & (iy >= 0) & (iy < len(y))
    return bounds, inside, iy[inside].astype(int), ix[inside].astype(int)


def render(row, out, protocol, geom, reader):
    start = pd.Timestamp(row.start_time)
    name = row.clip_id
    folder = out / name
    folder.mkdir(exist_ok=True)
    zarr = Path(protocol["seviri_root"]) / start.strftime("%Y/%Y%m%d.zarr")
    with xr.open_zarr(zarr, consolidated=True) as day:
        wkt = day.attrs["projection_wkt"]
    x, y = row.x_wl0, row.y_nu0
    bounds, inside, iy, ix = native_grid(geom["x_wl"][x:x+224], geom["y_nu"][y:y+224], wkt)
    clip = reader.load(row.start_time, origin_y=row.origin_y_native, origin_x=row.origin_x_native)
    times = pd.date_range(start, periods=7, freq="15min")
    for i, t in enumerate(times):
        path = Path(protocol["opera_root"]) / t.strftime("%Y/%m/%d/OPERA/COMP/OPERA@%Y%m%dT%H%M@0@DBZH_QIND.h5")
        frame = read_opera_h5(path, bounds=bounds)
        if frame.dbzh.shape != inside.shape or not inside.any():
            raise ValueError(f"Unexpected OPERA grid for {name}")
        save_field(folder / f"dbz{i}.png", frame.dbzh, "dbz", frame.is_undetect)
        save_field(folder / f"qi{i}.png", frame.qi, "qi", frame.is_undetect)
        if i < 6:
            ir = clip[3*i, 4]
            for field, a in [("ir", ir), ("btd", clip[3*i, 0] - ir)]:
                data = np.full(inside.shape, np.nan, dtype=np.float32)
                data[inside] = a[iy, ix]
                save_field(folder / f"{field}{i}.png", data, field)
    return dict(id=name, lat=round(row.center_lat, 1), lon=round(row.center_lon, 1),
                times=times.strftime("%d/%m/%Y · %H:%M").tolist(), regime=row.regime)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    root = args.dataset
    out = args.out or root / "gallery_raw"
    out.mkdir(parents=True, exist_ok=True)
    protocol = json.loads((root / "protocol.json").read_text(encoding="utf-8"))
    data = pd.concat([pd.read_csv(root / "manifests" / f"{s}.csv")
                      for s in ("diagnostic_before_after", "validation", "test")])
    ids = {p.name for p in (root / "gallery" / "cases").iterdir() if p.is_dir()}
    rows = data[data.clip_id.isin(ids)]
    if not ids or len(rows) != len(ids):
        raise ValueError("Gallery cases do not match manifests")
    reader = SeviriZarrClipReader(Path(protocol["seviri_root"]), num_frames=16, cadence_minutes=5, crop_size=224)
    cases = []
    try:
        with np.load(root / "view_geometry.npz") as geom:
            for row in rows.itertuples():
                cases.append(render(row, out, protocol, geom, reader))
                print(len(cases), row.clip_id, flush=True)
    finally:
        reader.close()
    template = Path(__file__).with_suffix(".html").read_text(encoding="utf-8")
    page = template.replace("__DATA__", json.dumps([cases, SCALES]).replace("<", "\\u003c"))
    (out / "index.html").write_text(page, encoding="utf-8")


if __name__ == "__main__":
    main()
