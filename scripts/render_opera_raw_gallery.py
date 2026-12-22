"""Render the original 224px SEVIRI crops and co-located OPERA observations."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr
from PIL import Image

from emma_gpm.opera_dataset import (
    build_clip_opera_targets, precompute_crop_opera_subgrid, read_opera_h5,
)
from emma_gpm.seviri_clips import SeviriZarrClipReader

SCALES = {
    "target": ([0, 10, 20, 30, 40, 50, 60, 65],
               ["102f68", "247aba", "24bcce", "62d57a", "ffe253", "ff793d", "de285d", "f9a5ef"]),
    "dbz": ([-32, 0, 10, 20, 30, 40, 50, 60, 75, 96],
            ["34435c", "426899", "38a6ce", "29c7a6", "96d663", "ffe253",
             "ff793d", "de285d", "c681ea", "fff0ff"]),
    "qi": ([0, .2, .5, 1], ["9d402e", "ffac57", "8bd5cf", "18648f"]),
    "ir": ([195, 220, 245, 270, 295], ["ffffff", "dbebf2", "8697b0", "354259", "0e1520"]),
}

# Channel order, sign and scale belong together. Keep the same K limits across clips.
DIFFERENCES = {
    "diff": ("WV_062", "IR_108", [-25, -12, -6, -2, 0, 4]),
    "wv62_wv73": ("WV_062", "WV_073", [-20, -10, -5, 0, 5]),
    "ir108_ir120": ("IR_108", "IR_120", [-5, -2, 0, 5, 10]),
    "ir108_ir87": ("IR_108", "IR_087", [-5, -2, 0, 5, 10]),
    "ir134_ir108": ("IR_134", "IR_108", [-30, -15, -5, 0, 10]),
    "wv73_ir108": ("WV_073", "IR_108", [-40, -20, -5, 0, 5]),
    "ir97_ir108": ("IR_097", "IR_108", [-40, -20, -5, 0, 10, 20]),
}
for key, (_, _, levels) in DIFFERENCES.items():
    if key == "diff":
        palette = ["101927", "244e84", "6bbad4", "f9f4dc", "ff9947", "c62954"]
    else:
        palette = ["142d63", "3886bc", "a3d8ec"][-levels.index(0):]
        palette += ["fff9e9", "f78f45", "ad1745"][:len(levels) - levels.index(0)]
        palette[-1] = "ad1745"
    SCALES[key] = (levels, palette)


def save_differences(folder, clip, channels):
    indices = {name: i for i, name in enumerate(channels)}
    for key, (left, right, _) in DIFFERENCES.items():
        for i, frame in enumerate(clip):
            save_field(folder / f"{key}_{i}.png", frame[indices[left]] - frame[indices[right]], key)


def save_field(path, values, name, undetect=None):
    levels, colors = SCALES[name]
    rgb = np.array([list(bytes.fromhex(c)) for c in colors])
    pixels = np.stack([np.interp(values, levels, col) for col in rgb.T], axis=-1)
    pixels[~np.isfinite(values)] = (15, 20, 30)
    if undetect is not None:
        pixels[undetect] = (203, 212, 221)
    if name == "target":
        # Reserve the exact floor colour for zero even for weak positive means.
        pixels[values > 0, 1] = np.maximum(pixels[values > 0, 1], rgb[0, 1] + 1)
    Image.fromarray(pixels.astype(np.uint8)).save(path, compress_level=2)


def save_training_maps(folder, targets):
    """Display the training targets in dBZ, before the optional division by 65."""
    for i, mask in enumerate(targets["valid_mask"]):
        zmax = targets["z_max_dbz"][i].astype(np.float32)
        zmean = targets["z_mean_dbz"][i].astype(np.float32)
        valid = mask & np.isfinite(zmax) & np.isfinite(zmean)
        for key, values in (("max", zmax), ("mean", zmean)):
            field = np.where(valid, values.clip(0, 65), np.nan)
            save_field(folder / f"train_{key}_{i}.png", field, "target")


def render(row, out, protocol, geom, reader, clutter):
    start = pd.Timestamp(row.start_time)
    name = row.clip_id
    folder = out / name
    folder.mkdir(exist_ok=True)
    zarr = Path(protocol["seviri_root"]) / start.strftime("%Y/%Y%m%d.zarr")
    with xr.open_zarr(zarr, consolidated=True) as day:
        wkt = day.attrs["projection_wkt"]
    x, y = row.x_wl0, row.y_nu0
    grid = precompute_crop_opera_subgrid(geom["x_wl"][x:x+224], geom["y_nu"][y:y+224],
                                        wkt, subgrid=3, halo_px=20)
    clip = reader.load(row.start_time, origin_y=row.origin_y_native, origin_x=row.origin_x_native)
    if clip.shape != (16, 7, 224, 224) or not np.isfinite(clip).all():
        raise ValueError(f"Invalid SEVIRI clip: {name}")
    for i, frame in enumerate(clip):
        for channel, field in zip(protocol["channels"], frame, strict=True):
            save_field(folder / f"{channel}_{i}.png", field, "ir")
    save_differences(folder, clip, protocol["channels"])

    times = pd.date_range(start, periods=7, freq="15min")
    paths = [Path(protocol["opera_root"]) / t.strftime("%Y/%m/%d/OPERA/COMP/OPERA@%Y%m%dT%H%M@0@DBZH_QIND.h5")
             for t in times]
    targets = build_clip_opera_targets(paths, grid, clutter_mask_full=clutter,
                                       qi_min=0.05, valid_frac_min=0.5)
    save_training_maps(folder, targets)
    # Centre sample for the raw view. Never index outside-coverage points as (0, 0).
    inside = grid["inside"][:, :, 1, 1]
    center = (grid["rr_rel"][:, :, 1, 1], grid["cc_rel"][:, :, 1, 1])
    for i, path in enumerate(paths):
        frame = read_opera_h5(path, bounds=grid["bounds"])
        und = inside & frame.is_undetect[center]
        for key, values in (("dbz", frame.dbzh), ("qi", frame.qi)):
            field = np.where(inside, values[center], np.nan)
            save_field(folder / f"{key}_{i}.png", field, key, und)
    timeline = list(pd.date_range(start, periods=16, freq="5min")) + [times[-1]]
    return dict(id=name, lat=round(row.center_lat, 1), lon=round(row.center_lon, 1),
                times=[t.strftime("%d/%m/%Y · %H:%M") for t in timeline], regime=row.regime)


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
    with np.load(root / "clutter_map_train_only.npz") as archive:
        clutter = archive["clutter_mask"]
    cases = []
    try:
        with np.load(root / "view_geometry.npz") as geom:
            for row in rows.itertuples():
                cases.append(render(row, out, protocol, geom, reader, clutter))
                print(len(cases), row.clip_id, flush=True)
    finally:
        reader.close()
    template = Path(__file__).with_suffix(".html").read_text(encoding="utf-8")
    page = template.replace("__DATA__", json.dumps([cases, SCALES, protocol["channels"], DIFFERENCES]).replace("<", "\\u003c"))
    (out / "index.html").write_text(page, encoding="utf-8")


if __name__ == "__main__":
    main()
