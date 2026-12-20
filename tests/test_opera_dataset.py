"""Unit tests for OPERA-SEVIRI dataset QC, soft targets, parallax, and orientation."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from emma_gpm.opera_dataset import (
    MSG_LON0_DEG,
    STATUS_ANOMALOUS_MASKED,
    STATUS_BORDER_UNDETECT_MASKED,
    STATUS_CLUTTER_MASKED,
    STATUS_DETECTED_VALID,
    STATUS_LOW_QI_MASKED,
    STATUS_NODATA,
    STATUS_UNDETECT_VALID,
    OperaRawFrame,
    accumulate_clutter_stats,
    classify_opera_pixels,
    compute_seviri_view_geometry,
    compute_soft_target_2km,
    finalize_clutter_mask,
    init_clutter_accumulators,
    intensity_smoothstep,
    northup_to_native_origin,
    orient_axes_northup_westleft,
)
from emma_gpm.seviri import RSS_CRS, THERMAL_CHANNELS
from emma_gpm.seviri_clips import SeviriZarrClipReader


def test_tristate_classification_and_undetect_with_nodata_qi():
    shape = (20, 20)
    dbzh = np.full(shape, np.nan, dtype=np.float32)
    qi = np.full(shape, np.nan, dtype=np.float32)
    is_nodata = np.zeros(shape, dtype=bool)
    is_undetect = np.zeros(shape, dtype=bool)
    is_detected = np.zeros(shape, dtype=bool)
    qi_valid = np.zeros(shape, dtype=bool)

    # Central undetect pixel with QIND == nodata MUST stay VALID negative (1)
    is_undetect[10, 10] = True
    # Valid strong echo with QI=0.3 (>0.2) -> DETECTED_VALID (2)
    is_detected[10, 11] = True
    dbzh[10, 11] = 45.0
    qi[10, 11] = 0.3
    qi_valid[10, 11] = True
    # Low-QI detected echo with QI=0.1 (<=0.2) -> LOW_QI_MASKED (3), never negative
    is_detected[10, 12] = True
    dbzh[10, 12] = 52.0
    qi[10, 12] = 0.1
    qi_valid[10, 12] = True
    # Anomalous > 75 dBZ -> ANOMALOUS_MASKED (5)
    is_detected[10, 13] = True
    dbzh[10, 13] = 98.0
    qi[10, 13] = 1.0
    qi_valid[10, 13] = True
    # Nodata block around corner -> BORDER_UNDETECT_MASKED (6) (>50% nodata in 11x11 window)
    is_nodata[0:10, 0:9] = True
    is_undetect[2, 7] = True
    is_nodata[2, 7] = False
    # Clutter mask override on high-QI echo -> CLUTTER_MASKED (4)
    clutter = np.zeros(shape, dtype=bool)
    clutter[10, 14] = True
    is_detected[10, 14] = True
    dbzh[10, 14] = 47.5
    qi[10, 14] = 1.0
    qi_valid[10, 14] = True

    status = classify_opera_pixels(
        dbzh, qi, is_nodata, is_undetect, is_detected, qi_valid, qi_min=0.2, clutter_mask=clutter
    )
    assert status[0, 0] == STATUS_NODATA
    assert status[10, 10] == STATUS_UNDETECT_VALID
    assert status[10, 11] == STATUS_DETECTED_VALID
    assert status[10, 12] == STATUS_LOW_QI_MASKED
    assert status[10, 13] == STATUS_ANOMALOUS_MASKED
    assert status[10, 14] == STATUS_CLUTTER_MASKED
    assert status[2, 7] == STATUS_BORDER_UNDETECT_MASKED


def test_soft_target_smoothstep_and_low_qi_exclusion():
    # Endpoints and midpoint of smoothstep
    vals = intensity_smoothstep(np.array([20.0, 35.0, 42.5, 50.0, 65.0]), 35.0, 50.0)
    assert np.allclose(vals, [0.0, 0.0, 0.5, 1.0, 1.0], atol=1e-6)

    # Uniform 55 dBZ core adjacent to a low-QI masked pixel MUST keep soft=1.0 (not diluted!)
    shape = (30, 30)
    dbzh = np.full(shape, 55.0, dtype=np.float32)
    status = np.full(shape, STATUS_DETECTED_VALID, dtype=np.uint8)
    status[15, 15] = STATUS_LOW_QI_MASKED
    soft, _ = compute_soft_target_2km(dbzh, status, sigma_km=4.0, cell_km=2.0, min_coverage=0.75)
    assert np.isnan(soft[15, 15])
    assert np.allclose(soft[14, 15], 1.0, atol=1e-5)
    assert np.allclose(soft[16, 15], 1.0, atol=1e-5)


def test_clutter_climatology_catches_hotspot_without_moving_storm():
    shape = (40, 40)
    acc = init_clutter_accumulators(shape)
    for step in range(100):
        z0 = np.full(shape, np.nan, dtype=np.float32)
        z1 = np.full(shape, np.nan, dtype=np.float32)
        nod = np.zeros(shape, dtype=bool)
        und0 = np.ones(shape, dtype=bool)
        und1 = np.ones(shape, dtype=bool)
        det0 = np.zeros(shape, dtype=bool)
        det1 = np.zeros(shape, dtype=bool)
        # Persistent stationary clutter tower at (20, 20)
        z0[20, 20] = 48.0
        z1[20, 20] = 48.0
        det0[20, 20] = det1[20, 20] = True
        und0[20, 20] = und1[20, 20] = False
        # Moving real convective cell sweeps once across row 5..14
        cy = 2 + (step // 35)
        cx = step % 35
        z0[cy, cx] = 52.0
        z1[cy, (cx + 1) % 35] = 52.0
        det0[cy, cx] = det1[cy, (cx + 1) % 35] = True
        und0[cy, cx] = und1[cy, (cx + 1) % 35] = False
        q = np.ones(shape, dtype=np.float32)
        qv = np.ones(shape, dtype=bool)
        accumulate_clutter_stats(
            acc,
            OperaRawFrame(z0, q, nod, und0, det0, qv),
            OperaRawFrame(z1, q, nod, und1, det1, qv),
        )

    mask, summary = finalize_clutter_mask(acc, min_obs=20, min_pairs=10)
    assert mask[20, 20] is np.bool_(True)
    assert mask[2, 10] is np.bool_(False)
    assert summary["clutter_pixels"] == 1


def test_parallax_vector_signs_and_magnitude():
    # Two points at ~47N: west of 9.5E and east of 9.5E
    from pyproj import Transformer

    tr = Transformer.from_crs("EPSG:4326", RSS_CRS, always_xy=True)
    for lon_deg, expected_sign_x in [(0.0, 1), (MSG_LON0_DEG, 0), (20.0, -1)]:
        xc, yc = tr.transform(lon_deg, 47.0)
        # Realistic SEVIRI 3 km native grid spacing
        x_wl = np.array([xc - 3000.0, xc, xc + 3000.0], dtype=np.float64)
        y_nu = np.array([yc + 3000.0, yc, yc - 3000.0], dtype=np.float64)
        geom = compute_seviri_view_geometry(x_wl, y_nu, RSS_CRS.to_wkt(), ref_height_km=10.0)
        # Radar is SOUTH of cloud top everywhere in Europe -> dp_y > 0 (~0.25 px/km -> 2.5 px @ 10 km)
        assert 0.18 < geom["dp_y_px_per_km"][1, 1] < 0.40
        if expected_sign_x > 0:
            assert geom["dp_x_px_per_km"][1, 1] > 0.03
        elif expected_sign_x < 0:
            assert geom["dp_x_px_per_km"][1, 1] < -0.03
        else:
            assert abs(geom["dp_x_px_per_km"][1, 1]) < 0.01


def test_northup_to_native_origin_matches_seviri_reader(tmp_path):
    # Create a synthetic daily Zarr with inverted axes (y ascending, x descending)
    H, W, T = 32, 40, 16
    day_dir = tmp_path / "2022" / "20220701.zarr"
    day_dir.parent.mkdir(parents=True)
    times = pd.date_range("2022-07-01 00:00:00", periods=T, freq="5min")
    # Native axes inverted like real MSG Zarr
    y_native = np.linspace(3_000_000.0, 3_093_000.0, H)
    x_native = np.linspace(2_000_000.0, 1_883_000.0, W)
    # Unique spatial pattern encoded in raw array
    yy, xx = np.meshgrid(np.arange(H), np.arange(W), indexing="ij")
    base = (yy * 100 + xx).astype(np.float32) + 200.0
    data = np.broadcast_to(base[None, None, :, :], (T, len(THERMAL_CHANNELS), H, W)).copy()
    ds = xr.Dataset(
        {"seviri": (("time", "channel", "y", "x"), data)},
        coords={"time": times, "channel": list(THERMAL_CHANNELS), "y": y_native, "x": x_native},
    )
    ds.to_zarr(day_dir, consolidated=True)

    y_nu, x_wl, y_flip, x_flip = orient_axes_northup_westleft(y_native, x_native)
    assert y_flip is True and x_flip is True
    # North-up/west-left full array
    full_nu = data[:, :, ::-1, ::-1]
    y_nu0, x_wl0, cs = 5, 7, 16
    expected_crop = full_nu[:, :, y_nu0 : y_nu0 + cs, x_wl0 : x_wl0 + cs]

    oy, ox = northup_to_native_origin(y_nu0, x_wl0, cs, H, W, y_flip, x_flip)
    with SeviriZarrClipReader(tmp_path, num_frames=16, cadence_minutes=5, crop_size=cs) as reader:
        loaded = reader.load("2022-07-01 00:00:00", origin_y=oy, origin_x=ox)

    assert np.array_equal(loaded, expected_crop)


def test_precompute_subgrid_clamps_outside_opera_indices():
    from pyproj import Transformer
    from emma_gpm.opera_dataset import precompute_crop_opera_subgrid

    tr = Transformer.from_crs("EPSG:4326", RSS_CRS, always_xy=True)
    # Crop spanning across southern edge of OPERA domain (~33-36N at 10E)
    xc, yc = tr.transform(10.0, 35.0)
    x_wl = xc + np.arange(-20, 20, dtype=np.float64) * 3000.0
    y_nu = yc - np.arange(-60, 60, dtype=np.float64) * 3000.0
    sg = precompute_crop_opera_subgrid(x_wl, y_nu, RSS_CRS.to_wkt(), subgrid=3, halo_px=5)
    r0, r1, c0, c1 = sg["bounds"]
    assert r1 > r0 and c1 > c0
    assert sg["rr_rel"].min() >= 0
    assert sg["rr_rel"].max() < (r1 - r0)
    assert sg["cc_rel"].min() >= 0
    assert sg["cc_rel"].max() < (c1 - c0)
    assert (~sg["inside"]).any() and sg["inside"].any()


def test_build_clip_opera_targets_preloaded_matches_file_slicing(tmp_path):
    import h5py
    from emma_gpm.opera_dataset import build_clip_opera_targets, read_opera_h5

    H, W = 16, 16
    paths = []
    full_frames = []
    for t in range(2):
        p = tmp_path / f"OPERA@20220701T00{t*15:02d}@0@DBZH_QIND.h5"
        z = np.full((H, W), -8888000.0, dtype=np.float32)
        q = np.full((H, W), -9999000.0, dtype=np.float32)
        z[4:10, 5:11] = 42.0 + t * 5.0
        q[4:10, 5:11] = 0.7
        with h5py.File(p, "w") as hf:
            g1 = hf.create_group("dataset1/data1")
            g1.create_dataset("data", data=z)
            w1 = hf["dataset1"].create_group("what")
            w1.attrs["gain"] = 1.0
            w1.attrs["offset"] = 0.0
            w1.attrs["nodata"] = -9999000.0
            w1.attrs["undetect"] = -8888000.0
            g2 = hf.create_group("dataset2/data1")
            g2.create_dataset("data", data=q)
            w2 = hf["dataset2"].create_group("what")
            w2.attrs["gain"] = 1.0
            w2.attrs["offset"] = 0.0
            w2.attrs["nodata"] = -9999000.0
            w2.attrs["undetect"] = -8888000.0
        paths.append(p)
        full_frames.append(read_opera_h5(p))

    rr_rel = np.broadcast_to(np.arange(4, dtype=np.int32)[:, None, None, None], (4, 4, 3, 3)).copy()
    cc_rel = np.broadcast_to(np.arange(4, dtype=np.int32)[None, :, None, None], (4, 4, 3, 3)).copy()
    sub_map = {
        "bounds": (4, 10, 5, 11),
        "rr_rel": rr_rel,
        "cc_rel": cc_rel,
        "inside": np.ones((4, 4, 3, 3), dtype=bool),
        "subgrid": 3,
        "crop_shape": (4, 4),
    }

    out_file = build_clip_opera_targets(paths, sub_map)
    out_ram = build_clip_opera_targets(paths, sub_map, preloaded_full_frames=full_frames)
    for k in out_file:
        assert np.array_equal(out_file[k], out_ram[k], equal_nan=True), f"Mismatch in {k}"
