"""OPERA-SEVIRI paired dataset construction, QC, targets, and PyTorch reader.

Implements the tri-state validity semantics, climatological clutter filtering,
soft continuous intensity targets, multi-threshold ordinal targets, analytical
MSG view-geometry/parallax vectors, and north-up/west-left alignment required
for downstream VideoMAE probing and fine-tuning on OPERA ODYSSEY composites.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence
import warnings

import numpy as np
import pandas as pd
from pyproj import CRS, Transformer
from scipy import ndimage

from .seviri_clips import SeviriZarrClipReader


# Explicit per-pixel OPERA observation/QC status codes (uint8).
STATUS_NODATA = 0
STATUS_UNDETECT_VALID = 1
STATUS_DETECTED_VALID = 2
STATUS_LOW_QI_MASKED = 3
STATUS_CLUTTER_MASKED = 4
STATUS_ANOMALOUS_MASKED = 5
STATUS_BORDER_UNDETECT_MASKED = 6

STATUS_LABELS: dict[int, str] = {
    STATUS_NODATA: "nodata",
    STATUS_UNDETECT_VALID: "undetect_valid",
    STATUS_DETECTED_VALID: "detected_valid",
    STATUS_LOW_QI_MASKED: "low_qi_masked",
    STATUS_CLUTTER_MASKED: "clutter_masked",
    STATUS_ANOMALOUS_MASKED: "anomalous_masked",
    STATUS_BORDER_UNDETECT_MASKED: "border_undetect_masked",
}

OPERA_LAEA_PROJ4 = (
    "+proj=laea +lat_0=55.0 +lon_0=10.0 +x_0=1950000.0 +y_0=-2100000.0 "
    "+units=m +ellps=WGS84"
)
OPERA_CELL_M = 2000.0
OPERA_SHAPE = (2200, 1900)

MSG_LON0_DEG = 9.5
MSG_SAT_ALT_M = 35_785_831.0
WGS84_A = 6_378_137.0
WGS84_F = 1.0 / 298.257223563
WGS84_E2 = WGS84_F * (2.0 - WGS84_F)


@dataclass(frozen=True)
class OperaRawFrame:
    """Decoded raw OPERA ODIM H5 reflectivity and quality index fields."""

    dbzh: np.ndarray
    qi: np.ndarray
    is_nodata: np.ndarray
    is_undetect: np.ndarray
    is_detected: np.ndarray
    qi_valid: np.ndarray
    path: Path | None = None


def _merged_odim_attrs(handle: Any, dataset_name: str) -> dict[str, Any]:
    attrs: dict[str, Any] = {}
    for sub in (f"{dataset_name}/what", f"{dataset_name}/data1/what"):
        if sub in handle:
            for key, value in handle[sub].attrs.items():
                attrs[key] = value
    return attrs


def read_opera_h5(
    path: str | Path,
    bounds: tuple[int, int, int, int] | None = None,
) -> OperaRawFrame:
    """Read DBZH and QIND separately from an OPERA ODIM H5 composite.

    Parameters
    ----------
    path:
        Path to ``OPERA@...@DBZH_QIND.h5``.
    bounds:
        Optional ``(r0, r1, c0, c1)`` slice in native OPERA pixel indices.
    """
    import h5py

    h5_path = Path(path)
    with h5py.File(h5_path, "r") as handle:
        za = _merged_odim_attrs(handle, "dataset1")
        qa = _merged_odim_attrs(handle, "dataset2")
        zd = handle["dataset1/data1/data"]
        qd = handle["dataset2/data1/data"]
        if bounds is None:
            zraw = np.asarray(zd[:], dtype=np.float64)
            qraw = np.asarray(qd[:], dtype=np.float64)
        else:
            r0, r1, c0, c1 = (int(v) for v in bounds)
            zraw = np.asarray(zd[r0:r1, c0:c1], dtype=np.float64)
            qraw = np.asarray(qd[r0:r1, c0:c1], dtype=np.float64)

    z_gain = float(za.get("gain", 1.0))
    z_offset = float(za.get("offset", 0.0))
    z_nodata = float(za.get("nodata", -9999000.0))
    z_undetect = float(za.get("undetect", -8888000.0))

    q_gain = float(qa.get("gain", 1.0))
    q_offset = float(qa.get("offset", 0.0))
    q_nodata = float(qa.get("nodata", -9999000.0))
    q_undetect = float(qa.get("undetect", -8888000.0))

    is_nodata = (~np.isfinite(zraw)) | (zraw == z_nodata)
    is_undetect = (~is_nodata) & (zraw == z_undetect)
    is_detected = (~is_nodata) & (~is_undetect)

    dbzh = np.where(is_detected, zraw * z_gain + z_offset, np.nan).astype(np.float32)
    qi_raw_valid = (
        np.isfinite(qraw) & (qraw != q_nodata) & (qraw != q_undetect)
    )
    qi_scaled = qraw * q_gain + q_offset
    qi_valid = (
        (~is_nodata)
        & qi_raw_valid
        & np.isfinite(qi_scaled)
        & (qi_scaled >= 0.0)
        & (qi_scaled <= 1.0)
    )
    qi = np.where(qi_valid, qi_scaled, np.nan).astype(np.float32)

    return OperaRawFrame(
        dbzh=dbzh,
        qi=qi,
        is_nodata=is_nodata,
        is_undetect=is_undetect,
        is_detected=is_detected,
        qi_valid=qi_valid,
        path=h5_path,
    )


def classify_opera_pixels(
    dbzh: np.ndarray,
    qi: np.ndarray,
    is_nodata: np.ndarray,
    is_undetect: np.ndarray,
    is_detected: np.ndarray,
    qi_valid: np.ndarray,
    *,
    qi_min: float = 0.2,
    dbz_min: float = -100.0,
    dbz_max: float = 75.0,
    clutter_mask: np.ndarray | None = None,
    border_nodata_size: int = 11,
    border_nodata_max_frac: float = 0.50,
) -> np.ndarray:
    """Assign tri-state OPERA status codes with explicit QC separation.

    Crucially:
    - ``undetect`` is marked ``STATUS_UNDETECT_VALID`` (negative ``y = 0``) even
      though OPERA ODYSSEY encodes ``QIND == nodata`` on 100% of undetect cells,
      unless surrounded by >50% ``nodata`` within a ~10 km radius.
    - ``detected`` echoes with ``QIND <= qi_min`` or invalid QIND are marked
      ``STATUS_LOW_QI_MASKED`` (ignored in the loss, never forced to ``y = 0``).
    """
    shape = dbzh.shape
    status = np.full(shape, STATUS_NODATA, dtype=np.uint8)

    nod = np.asarray(is_nodata, dtype=bool)
    und = np.asarray(is_undetect, dtype=bool) & (~nod)
    det = np.asarray(is_detected, dtype=bool) & (~nod) & (~und)
    qok = np.asarray(qi_valid, dtype=bool) & np.isfinite(qi)

    # Start by marking undetect cells valid, then guard composite blind borders.
    status[und] = STATUS_UNDETECT_VALID
    if border_nodata_size > 1 and nod.any() and und.any():
        nod_frac = ndimage.uniform_filter(
            nod.astype(np.float32),
            size=int(border_nodata_size),
            mode="nearest",
        )
        border_und = und & (nod_frac > float(border_nodata_max_frac))
        status[border_und] = STATUS_BORDER_UNDETECT_MASKED

    # Detected echoes: anomalous range check -> low-QI check -> valid detected.
    anom = det & ((~np.isfinite(dbzh)) | (dbzh < dbz_min) | (dbzh > dbz_max))
    det_phys = det & (~anom)
    low_qi = det_phys & ((~qok) | (qi <= qi_min))
    good_det = det_phys & qok & (qi > qi_min)

    status[anom] = STATUS_ANOMALOUS_MASKED
    status[low_qi] = STATUS_LOW_QI_MASKED
    status[good_det] = STATUS_DETECTED_VALID

    if clutter_mask is not None:
        cmask = np.asarray(clutter_mask, dtype=bool)
        if cmask.shape != shape:
            raise ValueError(f"clutter_mask shape {cmask.shape} != {shape}")
        # Mask any cell flagged as climatological clutter (never leave as y=0 or y=1).
        status[cmask & (~nod)] = STATUS_CLUTTER_MASKED

    return status


def intensity_smoothstep(
    dbzh: np.ndarray,
    low_dbz: float = 35.0,
    high_dbz: float = 50.0,
) -> np.ndarray:
    """Smooth cubic membership in [0, 1]: 0 at <=low_dbz, 1 at >=high_dbz."""
    if not np.isfinite([low_dbz, high_dbz]).all() or high_dbz <= low_dbz:
        raise ValueError("Require finite low_dbz < high_dbz.")
    x = np.clip((np.asarray(dbzh, dtype=np.float32) - low_dbz) / (high_dbz - low_dbz), 0.0, 1.0)
    return (x * x * (3.0 - 2.0 * x)).astype(np.float32)


def compute_soft_target_2km(
    dbzh: np.ndarray,
    status: np.ndarray,
    *,
    low_dbz: float = 35.0,
    high_dbz: float = 50.0,
    sigma_km: float = 5.0,
    cell_km: float = 2.0,
    min_coverage: float = 0.75,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute normalized Gaussian soft intensity target on the native 2 km grid.

    Low-QI, clutter, anomalous, and nodata cells are excluded from BOTH the
    numerator and the coverage denominator so they never dilute valid cores.
    """
    valid = (status == STATUS_UNDETECT_VALID) | (status == STATUS_DETECTED_VALID)
    member = np.zeros(dbzh.shape, dtype=np.float32)
    det_v = status == STATUS_DETECTED_VALID
    if det_v.any():
        member[det_v] = intensity_smoothstep(dbzh[det_v], low_dbz=low_dbz, high_dbz=high_dbz)

    sigma_px = float(sigma_km) / float(cell_km)
    cov = ndimage.gaussian_filter(
        valid.astype(np.float32), sigma=sigma_px, truncate=4.0, mode="constant", cval=0.0
    )
    num = ndimage.gaussian_filter(
        np.where(valid, member, 0.0).astype(np.float32),
        sigma=sigma_px,
        truncate=4.0,
        mode="constant",
        cval=0.0,
    )
    soft = np.full(dbzh.shape, np.nan, dtype=np.float32)
    usable = valid & (cov >= float(min_coverage) - 1e-6)
    soft[usable] = np.clip(num[usable] / cov[usable], 0.0, 1.0)
    return soft, cov


def init_clutter_accumulators(shape: tuple[int, int] = OPERA_SHAPE) -> dict[str, np.ndarray]:
    """Initialize integer accumulators for training-only clutter climatology."""
    return {
        "n_obs": np.zeros(shape, dtype=np.uint16),
        "n_ge35": np.zeros(shape, dtype=np.uint16),
        "n_ge45": np.zeros(shape, dtype=np.uint16),
        "n_over75": np.zeros(shape, dtype=np.uint16),
        "n_pairs": np.zeros(shape, dtype=np.uint16),
        "n_stuck40": np.zeros(shape, dtype=np.uint16),
    }


def accumulate_clutter_stats(
    acc: dict[str, np.ndarray],
    frame0: OperaRawFrame,
    frame1: OperaRawFrame,
    *,
    stuck_tol_dbz: float = 0.5,
) -> None:
    """Update clutter accumulators from a 15-minute pair of native OPERA frames."""
    for fr in (frame0, frame1):
        obs = ~fr.is_nodata
        acc["n_obs"] += obs.astype(np.uint16)
        det = fr.is_detected & np.isfinite(fr.dbzh)
        acc["n_over75"] += (det & (fr.dbzh > 75.0)).astype(np.uint16)
        phys = det & (fr.dbzh <= 95.0) & (fr.dbzh >= -100.0)
        acc["n_ge35"] += (phys & (fr.dbzh >= 35.0)).astype(np.uint16)
        acc["n_ge45"] += (phys & (fr.dbzh >= 45.0)).astype(np.uint16)

    both_obs = (~frame0.is_nodata) & (~frame1.is_nodata)
    acc["n_pairs"] += both_obs.astype(np.uint16)
    both_det = (
        frame0.is_detected
        & frame1.is_detected
        & np.isfinite(frame0.dbzh)
        & np.isfinite(frame1.dbzh)
        & (frame0.dbzh >= 40.0)
        & (frame0.dbzh <= 95.0)
        & (frame1.dbzh >= 40.0)
        & (frame1.dbzh <= 95.0)
    )
    stuck = both_det & (np.abs(frame1.dbzh - frame0.dbzh) <= float(stuck_tol_dbz))
    acc["n_stuck40"] += stuck.astype(np.uint16)


def finalize_clutter_mask(
    acc: dict[str, np.ndarray],
    *,
    min_obs: int = 20,
    min_pairs: int = 10,
    over75_rate_thr: float = 0.005,
    stuck_min_count: int = 3,
    stuck_rate_thr: float = 0.003,
    stuck_bg_factor: float = 5.0,
    ge45_rate_thr: float = 0.015,
    ge45_bg_factor: float = 4.0,
    median_size: int = 25,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Convert accumulators into a conservative native-2km static clutter mask."""
    n_obs = acc["n_obs"].astype(np.float32)
    n_pairs = acc["n_pairs"].astype(np.float32)
    n_stuck = acc["n_stuck40"].astype(np.float32)

    obs_ok = n_obs >= float(min_obs)
    pair_ok = n_pairs >= float(min_pairs)

    rate_over75 = np.divide(acc["n_over75"], n_obs, out=np.zeros_like(n_obs), where=n_obs > 0)
    rate_ge35 = np.divide(acc["n_ge35"], n_obs, out=np.zeros_like(n_obs), where=n_obs > 0)
    rate_ge45 = np.divide(acc["n_ge45"], n_obs, out=np.zeros_like(n_obs), where=n_obs > 0)
    rate_stuck40 = np.divide(n_stuck, n_pairs, out=np.zeros_like(n_pairs), where=n_pairs > 0)

    bg_ge45 = ndimage.median_filter(rate_ge45, size=int(median_size), mode="nearest")
    bg_stuck40 = ndimage.median_filter(rate_stuck40, size=int(median_size), mode="nearest")

    flag_over75 = obs_ok & (rate_over75 >= float(over75_rate_thr))
    flag_stuck40 = (
        pair_ok
        & (n_stuck >= float(stuck_min_count))
        & (rate_stuck40 >= float(stuck_rate_thr))
        & (rate_stuck40 > float(stuck_bg_factor) * np.maximum(bg_stuck40, 1e-4))
    )
    flag_ge45 = (
        obs_ok
        & (rate_ge45 >= float(ge45_rate_thr))
        & (rate_ge45 > float(ge45_bg_factor) * np.maximum(bg_ge45, 0.001))
    )

    clutter_mask = flag_over75 | flag_stuck40 | flag_ge45
    active = int(obs_ok.sum())
    summary = {
        "shape": list(clutter_mask.shape),
        "active_observed_pixels": active,
        "clutter_pixels": int(clutter_mask.sum()),
        "clutter_fraction_of_observed": float(clutter_mask.sum() / max(active, 1)),
        "flag_over75_pixels": int(flag_over75.sum()),
        "flag_stuck40_pixels": int(flag_stuck40.sum()),
        "flag_ge45_pixels": int(flag_ge45.sum()),
        "max_rate_ge45": float(rate_ge45.max()),
        "max_rate_stuck40": float(rate_stuck40.max()),
        "thresholds": {
            "min_obs": min_obs,
            "min_pairs": min_pairs,
            "over75_rate_thr": over75_rate_thr,
            "stuck_min_count": stuck_min_count,
            "stuck_rate_thr": stuck_rate_thr,
            "stuck_bg_factor": stuck_bg_factor,
            "ge45_rate_thr": ge45_rate_thr,
            "ge45_bg_factor": ge45_bg_factor,
            "median_size": median_size,
        },
        "rates": {
            "rate_ge35": rate_ge35,
            "rate_ge45": rate_ge45,
            "rate_stuck40": rate_stuck40,
            "rate_over75": rate_over75,
        },
    }
    return clutter_mask, summary


def orient_axes_northup_westleft(
    y: np.ndarray,
    x: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, bool, bool]:
    """Ensure ``y`` is strictly descending (north-up) and ``x`` ascending (west-left)."""
    y = np.asarray(y, dtype=np.float64)
    x = np.asarray(x, dtype=np.float64)
    y_flip = bool(y[0] < y[-1])
    x_flip = bool(x[0] > x[-1])
    y_nu = y[::-1].copy() if y_flip else y.copy()
    x_wl = x[::-1].copy() if x_flip else x.copy()
    if not np.all(np.diff(y_nu) < 0):
        raise ValueError("y coordinates must be strictly monotonic.")
    if not np.all(np.diff(x_wl) > 0):
        raise ValueError("x coordinates must be strictly monotonic.")
    return y_nu, x_wl, y_flip, x_flip


def northup_to_native_origin(
    y_nu0: int,
    x_wl0: int,
    crop_size: int,
    height: int,
    width: int,
    y_flip: bool,
    x_flip: bool,
) -> tuple[int, int]:
    """Map north-up/west-left crop origin to native Zarr indices for SeviriZarrClipReader."""
    if y_nu0 < 0 or x_wl0 < 0 or y_nu0 + crop_size > height or x_wl0 + crop_size > width:
        raise ValueError("Requested north-up crop exceeds domain bounds.")
    origin_y = (height - (y_nu0 + crop_size)) if y_flip else y_nu0
    origin_x = (width - (x_wl0 + crop_size)) if x_flip else x_wl0
    return int(origin_y), int(origin_x)


def compute_seviri_view_geometry(
    x_wl: np.ndarray,
    y_nu: np.ndarray,
    projection_wkt: str,
    *,
    sat_lon_deg: float = MSG_LON0_DEG,
    sat_alt_m: float = MSG_SAT_ALT_M,
    ref_height_km: float = 10.0,
) -> dict[str, np.ndarray]:
    """Compute exact MSG parallax vectors per km of cloud-top height on north-up SEVIRI grid.

    Sign convention:
    - ``dp_y_px_per_km = (row_radar - row_cloudtop) / ref_height_km``:
      POSITIVE in Europe (radar precipitation core is SOUTH of the cloud top).
    - ``dp_x_px_per_km = (col_radar - col_cloudtop) / ref_height_km``:
      NEGATIVE east of 9.5 deg E, POSITIVE west of 9.5 deg E.
    """
    sev_crs = CRS.from_wkt(projection_wkt)
    tr_to_ll = Transformer.from_crs(sev_crs, "EPSG:4326", always_xy=True)
    tr_to_geos = Transformer.from_crs("EPSG:4326", sev_crs, always_xy=True)
    tr_ll_to_ecef = Transformer.from_crs("EPSG:4326", "EPSG:4978", always_xy=True)
    tr_ecef_to_ll = Transformer.from_crs("EPSG:4978", "EPSG:4326", always_xy=True)

    xx, yy = np.meshgrid(x_wl, y_nu)
    dx_m = float(np.median(np.abs(np.diff(x_wl))))
    dy_m = float(np.median(np.abs(np.diff(y_nu))))
    # North-up/west-left: col increases with +x, row increases with -y
    lon, lat = tr_to_ll.transform(xx, yy)
    valid = np.isfinite(lon) & np.isfinite(lat)

    # Satellite ECEF position directly above (sat_lon_deg, 0, sat_alt_m)
    sx, sy, sz = tr_ll_to_ecef.transform(sat_lon_deg, 0.0, sat_alt_m)

    dp_y = np.full(lon.shape, np.nan, dtype=np.float32)
    dp_x = np.full(lon.shape, np.nan, dtype=np.float32)
    cos_z = np.full(lon.shape, np.nan, dtype=np.float32)

    if valid.any():
        lv = lon[valid]
        av = lat[valid]
        # Cloud top at height h above ground point (lv, av)
        h_m = np.full_like(lv, float(ref_height_km) * 1000.0)
        p0x, p0y, p0z = tr_ll_to_ecef.transform(lv, av, np.zeros_like(lv))
        phx, phy, phz = tr_ll_to_ecef.transform(lv, av, h_m)

        # Local upward surface normal from ellipsoid gradient at ground point
        nx = p0x / (WGS84_A ** 2)
        ny = p0y / (WGS84_A ** 2)
        nz = p0z / ((WGS84_A * (1.0 - WGS84_F)) ** 2)
        n_norm = np.sqrt(nx * nx + ny * ny + nz * nz)
        nx, ny, nz = nx / n_norm, ny / n_norm, nz / n_norm

        # Line-of-sight vector from ground point toward satellite
        vx, vy, vz = sx - p0x, sy - p0y, sz - p0z
        v_norm = np.sqrt(vx * vx + vy * vy + vz * vz)
        cos_z[valid] = np.clip((nx * vx + ny * vy + nz * vz) / v_norm, 0.0, 1.0).astype(np.float32)

        # Ray from satellite through cloud top (phx, phy, phz) intersected with WGS84 ellipsoid (h=0)
        rx, ry, rz = phx - sx, phy - sy, phz - sz
        b2 = (WGS84_A * (1.0 - WGS84_F)) ** 2
        a2 = WGS84_A ** 2
        A = (rx * rx + ry * ry) / a2 + (rz * rz) / b2
        B = 2.0 * ((sx * rx + sy * ry) / a2 + (sz * rz) / b2)
        C = (sx * sx + sy * sy) / a2 + (sz * sz) / b2 - 1.0
        disc = np.maximum(B * B - 4.0 * A * C, 0.0)
        t_hit = (-B - np.sqrt(disc)) / (2.0 * A)
        gx, gy, gz = sx + t_hit * rx, sy + t_hit * ry, sz + t_hit * rz

        lon_app, lat_app, _ = tr_ecef_to_ll.transform(gx, gy, gz)
        x_app, y_app = tr_to_geos.transform(lon_app, lat_app)

        # Apparent cloud-top position minus true ground (radar) position
        dcol_radar_minus_ct = (xx[valid] - x_app) / dx_m
        drow_radar_minus_ct = (y_app - yy[valid]) / dy_m
        dp_x[valid] = (dcol_radar_minus_ct / float(ref_height_km)).astype(np.float32)
        dp_y[valid] = (drow_radar_minus_ct / float(ref_height_km)).astype(np.float32)

    lat_f = np.where(valid, lat, np.nan).astype(np.float32)
    lon_f = np.where(valid, lon, np.nan).astype(np.float32)
    # 4-channel normalized decoder conditioning map
    geom_4ch = np.stack(
        [
            np.where(valid, dp_y, 0.0).astype(np.float32),
            np.where(valid, dp_x, 0.0).astype(np.float32),
            np.where(valid, (lat_f - 47.5) / 15.0, 0.0).astype(np.float32),
            np.where(valid, cos_z, 0.0).astype(np.float32),
        ],
        axis=0,
    )
    return {
        "lat": lat_f,
        "lon": lon_f,
        "dp_y_px_per_km": dp_y,
        "dp_x_px_per_km": dp_x,
        "cos_zenith": cos_z,
        "geom_4ch": geom_4ch,
        "x_wl": x_wl.astype(np.float64),
        "y_nu": y_nu.astype(np.float64),
    }


def precompute_crop_opera_subgrid(
    x_wl_crop: np.ndarray,
    y_nu_crop: np.ndarray,
    seviri_wkt: str,
    *,
    subgrid: int = 3,
    halo_px: int = 20,
    opera_shape: tuple[int, int] = OPERA_SHAPE,
) -> dict[str, Any]:
    """Map subgrid x subgrid points per north-up SEVIRI pixel to native OPERA indices."""
    crop_h = len(y_nu_crop)
    crop_w = len(x_wl_crop)
    dx = float(np.median(np.abs(np.diff(x_wl_crop))))
    dy = float(np.median(np.abs(np.diff(y_nu_crop))))
    offsets = (np.arange(subgrid, dtype=np.float64) + 0.5) / float(subgrid) - 0.5

    xs = (x_wl_crop[:, None] + offsets[None, :] * dx).reshape(-1)
    ys = (y_nu_crop[:, None] - offsets[None, :] * dy).reshape(-1)
    xg, yg = np.meshgrid(xs, ys)

    sev_crs = CRS.from_wkt(seviri_wkt)
    tr = Transformer.from_crs(sev_crs, CRS.from_proj4(OPERA_LAEA_PROJ4), always_xy=True)
    Xop, Yop = tr.transform(xg, yg)
    rr = np.floor(-Yop / OPERA_CELL_M)
    cc = np.floor(Xop / OPERA_CELL_M)
    H_op, W_op = opera_shape
    inside = np.isfinite(rr) & np.isfinite(cc) & (rr >= 0) & (rr < H_op) & (cc >= 0) & (cc < W_op)
    rr_i = np.where(inside, rr, 0).astype(np.int32)
    cc_i = np.where(inside, cc, 0).astype(np.int32)

    if inside.any():
        r0 = max(0, int(rr_i[inside].min()) - halo_px)
        r1 = min(H_op, int(rr_i[inside].max()) + 1 + halo_px)
        c0 = max(0, int(cc_i[inside].min()) - halo_px)
        c1 = min(W_op, int(cc_i[inside].max()) + 1 + halo_px)
    else:
        r0 = r1 = c0 = c1 = 0

    rr_rel = np.where(inside, rr_i - r0, 0)
    cc_rel = np.where(inside, cc_i - c0, 0)
    return {
        "bounds": (r0, r1, c0, c1),
        "rr_rel": rr_rel.reshape(crop_h, subgrid, crop_w, subgrid).transpose(0, 2, 1, 3),
        "cc_rel": cc_rel.reshape(crop_h, subgrid, crop_w, subgrid).transpose(0, 2, 1, 3),
        "inside": inside.reshape(crop_h, subgrid, crop_w, subgrid).transpose(0, 2, 1, 3),
        "subgrid": subgrid,
        "crop_shape": (crop_h, crop_w),
    }


def build_legacy_mask_d_2km(
    dbzh: np.ndarray,
    qi: np.ndarray,
    is_nodata: np.ndarray,
    is_undetect: np.ndarray,
    is_detected: np.ndarray,
    qi_valid: np.ndarray,
    *,
    low_dbz: float = 40.0,
    seed_dbz: float = 50.0,
    closing_km: float = 4.0,
    edge_sigma_km: float = 4.0,
    cell_km: float = 2.0,
) -> np.ndarray:
    """Reproduce legacy Mask D (strict QI > 0.5, 50/40 hysteresis, closing, Gaussian)."""
    phys = is_detected & np.isfinite(dbzh) & (dbzh >= -100.0) & (dbzh <= 95.0)
    observed = (~is_nodata) & (is_undetect | phys)
    q_gt05 = qi_valid & np.isfinite(qi) & (qi > 0.5) & (qi <= 1.0)
    valid_echo = phys & q_gt05

    support = valid_echo & (dbzh >= low_dbz)
    seeds = valid_echo & (dbzh >= seed_dbz)
    if not seeds.any():
        return np.zeros(dbzh.shape, dtype=bool)

    r_px = int(np.ceil(closing_km / cell_km))
    yy, xx = np.mgrid[-r_px : r_px + 1, -r_px : r_px + 1]
    disk = (xx * cell_km) ** 2 + (yy * cell_km) ** 2 <= closing_km ** 2
    closed = (ndimage.binary_closing(support, structure=disk) | support) & valid_echo
    region = ndimage.binary_propagation(seeds, mask=closed)

    sigma_px = edge_sigma_km / cell_km
    cov = ndimage.gaussian_filter(observed.astype(np.float64), sigma=sigma_px, truncate=4.0, mode="constant", cval=0.0)
    sm = ndimage.gaussian_filter(region.astype(np.float64), sigma=sigma_px, truncate=4.0, mode="constant", cval=0.0)
    ratio = np.divide(sm, cov, out=np.zeros_like(sm), where=cov > 0)
    return (
        observed
        & (cov >= 0.95 - 1e-12)
        & (ratio >= 0.5)
        & valid_echo
        & (dbzh >= 5.0)
    )


def _aggregate_status_from_subpixels(
    sub_status: np.ndarray,
    inside: np.ndarray,
    valid_frac_min: float = 0.5,
) -> tuple[np.ndarray, np.ndarray]:
    """Aggregate (H, W, K) native status codes into SEVIRI (H, W) status + valid_mask."""
    s = np.where(inside, sub_status, STATUS_NODATA)
    is_und_v = s == STATUS_UNDETECT_VALID
    is_det_v = s == STATUS_DETECTED_VALID
    is_v = is_und_v | is_det_v
    valid_frac = is_v.mean(axis=-1)
    valid_mask = valid_frac >= float(valid_frac_min)

    # Priority among invalid codes when cell is not sufficiently valid.
    out = np.full(s.shape[:2], STATUS_NODATA, dtype=np.uint8)
    for code in (
        STATUS_BORDER_UNDETECT_MASKED,
        STATUS_LOW_QI_MASKED,
        STATUS_ANOMALOUS_MASKED,
        STATUS_CLUTTER_MASKED,
    ):
        out[np.any(s == code, axis=-1)] = code

    out[valid_mask] = STATUS_UNDETECT_VALID
    out[valid_mask & np.any(is_det_v, axis=-1)] = STATUS_DETECTED_VALID
    return out, valid_mask


def build_clip_opera_targets(
    h5_paths: Sequence[str | Path],
    subgrid_map: Mapping[str, Any],
    *,
    clutter_mask_full: np.ndarray | None = None,
    preloaded_full_frames: Sequence[OperaRawFrame] | None = None,
    qi_min: float = 0.2,
    soft_low_dbz: float = 35.0,
    soft_high_dbz: float = 50.0,
    soft_sigma_km: float = 5.0,
    soft_min_coverage: float = 0.75,
    valid_frac_min: float = 0.5,
    include_legacy_mask_d: bool = False,
) -> dict[str, np.ndarray]:
    """Build multi-head OPERA targets on a north-up SEVIRI crop for all radar frames."""
    r0, r1, c0, c1 = subgrid_map["bounds"]
    rr_rel = subgrid_map["rr_rel"]
    cc_rel = subgrid_map["cc_rel"]
    inside = subgrid_map["inside"]
    crop_h, crop_w = subgrid_map["crop_shape"]
    n_t = len(h5_paths)

    clutter_sub = None
    if clutter_mask_full is not None and r1 > r0 and c1 > c0:
        clutter_sub = clutter_mask_full[r0:r1, c0:c1]

    frames: list[OperaRawFrame] = []
    if preloaded_full_frames is not None:
        if len(preloaded_full_frames) != n_t:
            raise ValueError(
                f"preloaded_full_frames length {len(preloaded_full_frames)} != h5_paths length {n_t}"
            )
        for full_fr in preloaded_full_frames:
            frames.append(
                OperaRawFrame(
                    dbzh=full_fr.dbzh[r0:r1, c0:c1],
                    qi=full_fr.qi[r0:r1, c0:c1],
                    is_nodata=full_fr.is_nodata[r0:r1, c0:c1],
                    is_undetect=full_fr.is_undetect[r0:r1, c0:c1],
                    is_detected=full_fr.is_detected[r0:r1, c0:c1],
                    qi_valid=full_fr.qi_valid[r0:r1, c0:c1],
                    path=full_fr.path,
                )
            )
    else:
        for p in h5_paths:
            frames.append(read_opera_h5(p, bounds=(r0, r1, c0, c1)))

    # Per-sequence anti-stuck guard: identical >=40 dBZ across ALL frames in this window
    seq_stuck = np.zeros((r1 - r0, c1 - c0), dtype=bool)
    if n_t >= 4 and r1 > r0 and c1 > c0:
        z_stack = np.stack([fr.dbzh for fr in frames], axis=0)
        in_rng = np.all(np.isfinite(z_stack) & (z_stack >= 40.0) & (z_stack <= 95.0), axis=0)
        if in_rng.any():
            span = np.ptp(np.where(in_rng[None], z_stack, 0.0), axis=0)
            seq_stuck = in_rng & (span == 0.0)

    combined_clutter = seq_stuck if clutter_sub is None else (clutter_sub | seq_stuck)

    valid_mask = np.zeros((n_t, crop_h, crop_w), dtype=bool)
    status_out = np.full((n_t, crop_h, crop_w), STATUS_NODATA, dtype=np.uint8)
    soft_out = np.full((n_t, crop_h, crop_w), np.nan, dtype=np.float16)
    z_max_out = np.full((n_t, crop_h, crop_w), np.nan, dtype=np.float16)
    z_mean_out = np.full((n_t, crop_h, crop_w), np.nan, dtype=np.float16)
    z_p90_out = np.full((n_t, crop_h, crop_w), np.nan, dtype=np.float16)
    qi_mean_out = np.zeros((n_t, crop_h, crop_w), dtype=np.float16)
    ord_1px = np.full((n_t, crop_h, crop_w), 255, dtype=np.uint8)
    ord_3px = np.full((n_t, crop_h, crop_w), 255, dtype=np.uint8)
    legacy_d = np.zeros((n_t, crop_h, crop_w), dtype=bool) if include_legacy_mask_d else None
    raw_z_center = np.full((n_t, crop_h, crop_w), np.nan, dtype=np.float16) if include_legacy_mask_d else None

    sub_k = inside.shape[2] * inside.shape[3]
    inside_f = inside.reshape(crop_h, crop_w, sub_k)
    rr_f = rr_rel.reshape(crop_h, crop_w, sub_k)
    cc_f = cc_rel.reshape(crop_h, crop_w, sub_k)
    center_idx = sub_k // 2

    for t, fr in enumerate(frames):
        if r1 <= r0 or c1 <= c0:
            continue
        st2 = classify_opera_pixels(
            fr.dbzh,
            fr.qi,
            fr.is_nodata,
            fr.is_undetect,
            fr.is_detected,
            fr.qi_valid,
            qi_min=qi_min,
            clutter_mask=combined_clutter,
        )
        soft2, _ = compute_soft_target_2km(
            fr.dbzh,
            st2,
            low_dbz=soft_low_dbz,
            high_dbz=soft_high_dbz,
            sigma_km=soft_sigma_km,
            cell_km=2.0,
            min_coverage=soft_min_coverage,
        )

        sub_st = st2[rr_f, cc_f]
        sub_soft = soft2[rr_f, cc_f]
        sub_z = fr.dbzh[rr_f, cc_f]
        sub_q = fr.qi[rr_f, cc_f]

        cell_st, cell_v = _aggregate_status_from_subpixels(sub_st, inside_f, valid_frac_min=valid_frac_min)
        valid_mask[t] = cell_v
        status_out[t] = cell_st

        # Valid sub-pixels (undetect=1 or detected=2)
        sub_is_det = inside_f & (sub_st == STATUS_DETECTED_VALID)
        sub_is_und = inside_f & (sub_st == STATUS_UNDETECT_VALID)
        sub_is_v = sub_is_det | sub_is_und

        # Soft target: mean of finite soft2 values on valid sub-pixels
        soft_fin = sub_is_v & np.isfinite(sub_soft)
        soft_cnt = soft_fin.sum(axis=-1)
        soft_sum = np.where(soft_fin, sub_soft, 0.0).sum(axis=-1)
        has_soft = cell_v & (soft_cnt > 0)
        soft_arr = np.full((crop_h, crop_w), np.nan, dtype=np.float32)
        soft_arr[has_soft] = soft_sum[has_soft] / soft_cnt[has_soft]
        # Valid cells without soft coverage fall back to NaN valid exclusion
        soft_out[t] = soft_arr.astype(np.float16)

        # Reflectivity max, clipped-positive footprint mean (0..75 dBZ), & p90 on valid sub-pixels
        z_sub_val = np.where(sub_is_det, sub_z, np.where(sub_is_und, -32.0, np.nan))
        z_fill_max = np.where(np.isfinite(z_sub_val), z_sub_val, -999.0)
        zmax = z_fill_max.max(axis=-1)
        zmax_arr = np.where(cell_v & (zmax > -500.0), zmax, np.nan).astype(np.float32)
        z_max_out[t] = zmax_arr.astype(np.float16)

        z_pos_sub = np.where(sub_is_det & np.isfinite(sub_z), np.clip(sub_z, 0.0, 75.0), 0.0)
        v_cnt_f = np.maximum(sub_is_v.sum(axis=-1), 1).astype(np.float32)
        zmean_arr = np.where(cell_v, z_pos_sub.sum(axis=-1) / v_cnt_f, np.nan).astype(np.float32)
        z_mean_out[t] = zmean_arr.astype(np.float16)

        # Fast approximate p90 on sorted valid subpixels (K=9 -> index int(0.9*(count-1)))
        z_sort = np.sort(np.where(np.isfinite(z_sub_val), z_sub_val, 999.0), axis=-1)
        v_cnt = np.isfinite(z_sub_val).sum(axis=-1)
        p90_idx = np.clip(np.rint(0.9 * np.maximum(v_cnt - 1, 0)).astype(np.int32), 0, sub_k - 1)
        zp90 = np.take_along_axis(z_sort, p90_idx[..., None], axis=-1)[..., 0]
        zp90_arr = np.where(cell_v & (v_cnt > 0), zp90, np.nan).astype(np.float32)
        z_p90_out[t] = zp90_arr.astype(np.float16)

        # QI mean on detected valid sub-pixels (1.0 on pure undetect valid, 0.0 on invalid)
        q_fin = sub_is_det & np.isfinite(sub_q)
        q_cnt = q_fin.sum(axis=-1)
        q_sum = np.where(q_fin, sub_q, 0.0).sum(axis=-1)
        qi_arr = np.zeros((crop_h, crop_w), dtype=np.float32)
        qi_arr[cell_st == STATUS_UNDETECT_VALID] = 1.0
        has_q = cell_v & (q_cnt > 0)
        qi_arr[has_q] = q_sum[has_q] / q_cnt[has_q]
        qi_mean_out[t] = qi_arr.astype(np.float16)

        # Multi-threshold ordinal class: 0:<35, 1:35-40, 2:40-50, 3:>=50, 255:invalid
        o1 = np.full((crop_h, crop_w), 255, dtype=np.uint8)
        o1[cell_v] = 0
        o1[cell_v & (zmax_arr >= 35.0)] = 1
        o1[cell_v & (zmax_arr >= 40.0)] = 2
        o1[cell_v & (zmax_arr >= 50.0)] = 3
        ord_1px[t] = o1

        # 3x3 max-pooled ordinal target (handles 1-px parallax uncertainty)
        o1_signed = np.where(cell_v, o1.astype(np.int16), -1)
        o3_max = ndimage.maximum_filter(o1_signed, size=3, mode="nearest")
        o3 = np.where(cell_v & (o3_max >= 0), o3_max, 255).astype(np.uint8)
        ord_3px[t] = o3

        if include_legacy_mask_d and legacy_d is not None and raw_z_center is not None:
            ld2 = build_legacy_mask_d_2km(
                fr.dbzh, fr.qi, fr.is_nodata, fr.is_undetect, fr.is_detected, fr.qi_valid
            )
            legacy_d[t] = inside_f[..., center_idx] & ld2[rr_f[..., center_idx], cc_f[..., center_idx]]
            raw_c = fr.dbzh[rr_f[..., center_idx], cc_f[..., center_idx]]
            raw_z_center[t] = np.where(inside_f[..., center_idx], raw_c, np.nan).astype(np.float16)

    result: dict[str, np.ndarray] = {
        "valid_mask": valid_mask,
        "status": status_out,
        "soft_target": soft_out,
        "z_max_dbz": z_max_out,
        "z_mean_dbz": z_mean_out,
        "z_p90_dbz": z_p90_out,
        "qi_mean": qi_mean_out,
        "ord_1px": ord_1px,
        "ord_3px": ord_3px,
    }
    if include_legacy_mask_d and legacy_d is not None and raw_z_center is not None:
        result["legacy_mask_d"] = legacy_d
        result["raw_z_center"] = raw_z_center
    return result


class OperaSeviriDataset:
    """PyTorch-compatible dataset pairing 16-frame 7ch SEVIRI clips with OPERA targets.

    Returns a dictionary containing:
    - ``pixel_values``: ``(16, 7, 224, 224)`` float32 in Kelvin (or globally normalized)
    - ``view_geometry``: ``(4, 224, 224)`` float32 ``[dp_y_px_per_km, dp_x_px_per_km, lat_norm, cos_zenith]``
    - ``radar_frame_indices``: int64 indices in ``0..15`` (e.g. ``[0, 3, 6, 9, 12, 15]``)
    - ``valid_mask``: bool ``(16, 224, 224)`` (True on valid radar observations aligned with ``ord_1px != 255``; False on non-radar intermediate frames and invalid cells)
    - ``soft_valid_mask``: bool ``(16, 224, 224)`` (subset of ``valid_mask`` where the spatially smoothed ``soft_target`` has sufficient Gaussian coverage)
    - ``soft_target``: float32 ``(16, 224, 224)`` (0 where invalid; always multiply loss by ``soft_valid_mask``)
    - ``soft_local``: float32 ``(16, 224, 224)`` (unsmoothed ``intensity_smoothstep(z_max_dbz, 35, 50)`` available on all ``valid_mask`` cells)
    - ``ord_1px`` / ``ord_3px``: int64 ``(16, 224, 224)`` in ``{0,1,2,3}`` or ``255`` (ignore_index)
    - ``z_max_dbz``: float32 ``(16, 224, 224)`` (0 where invalid)
    - ``qi_mean``: float32 ``(16, 224, 224)``
    - ``regime`` / ``clip_id``: metadata strings
    """

    def __init__(
        self,
        manifest_path: str | Path,
        seviri_root: str | Path,
        dataset_root: str | Path,
        *,
        global_mean: float | None = None,
        global_std: float | None = None,
        qi_threshold: float = 0.2,
        num_frames: int = 16,
        crop_size: int = 224,
    ) -> None:
        self.dataset_root = Path(dataset_root)
        self.manifest = pd.read_csv(manifest_path).reset_index(drop=True)
        self.seviri_root = Path(seviri_root)
        self.global_mean = global_mean
        self.global_std = global_std
        self.qi_threshold = float(qi_threshold)
        if self.qi_threshold > 0.2 + 1e-6:
            warnings.warn(
                f"OperaSeviriDataset qi_threshold={self.qi_threshold} filters aggregated cell-mean "
                "qi_mean at runtime, NOT native 2 km pixel QI. For a true native QI ablation, "
                "re-materialize targets with build_clip_opera_targets(..., qi_min=...).",
                UserWarning,
                stacklevel=2,
            )
        self.num_frames = int(num_frames)
        self.crop_size = int(crop_size)
        self._reader: SeviriZarrClipReader | None = None
        geom_path = self.dataset_root / "view_geometry.npz"
        with np.load(geom_path) as g:
            self._geom_4ch = np.asarray(g["geom_4ch"], dtype=np.float32)

    def _get_reader(self) -> SeviriZarrClipReader:
        if self._reader is None:
            self._reader = SeviriZarrClipReader(
                self.seviri_root,
                num_frames=self.num_frames,
                cadence_minutes=5,
                crop_size=self.crop_size,
            )
        return self._reader

    def close(self) -> None:
        if self._reader is not None:
            self._reader.close()
            self._reader = None

    def __len__(self) -> int:
        return len(self.manifest)

    def __getitem__(self, index: int) -> dict[str, Any]:
        row = self.manifest.iloc[index]
        clip = self._get_reader().load(
            row["start_time"],
            origin_y=int(row["origin_y_native"]),
            origin_x=int(row["origin_x_native"]),
            global_mean=self.global_mean,
            global_std=self.global_std,
        )
        y_nu0 = int(row["y_nu0"])
        x_wl0 = int(row["x_wl0"])
        view_geom = self._geom_4ch[:, y_nu0 : y_nu0 + self.crop_size, x_wl0 : x_wl0 + self.crop_size].copy()

        target_path = self.dataset_root / str(row["target_relpath"])
        with np.load(target_path) as td:
            radar_idx = np.asarray(td["radar_frame_indices"], dtype=np.int64)
            v_sub = np.asarray(td["valid_mask"], dtype=bool)
            st_sub = np.asarray(td["status"], dtype=np.uint8)
            soft_sub = np.asarray(td["soft_target"], dtype=np.float32)
            zmax_sub = np.asarray(td["z_max_dbz"], dtype=np.float32)
            qi_sub = np.asarray(td["qi_mean"], dtype=np.float32)
            o1_sub = np.asarray(td["ord_1px"], dtype=np.int64)
            o3_sub = np.asarray(td["ord_3px"], dtype=np.int64)

        # Optional stricter QI ablation at training/eval time (e.g. qi_threshold=0.5)
        if self.qi_threshold > 0.2 + 1e-6:
            v_sub = v_sub & ((st_sub == STATUS_UNDETECT_VALID) | (qi_sub > self.qi_threshold))

        # Scatter valid targets onto the full 16-frame timeline without interpolation.
        # valid_mask tracks radar observation validity (aligned with ord_1px != 255 and z_max_dbz).
        # soft_valid_mask tracks the stricter subset where smoothed soft_target is finite.
        valid_16 = np.zeros((self.num_frames, self.crop_size, self.crop_size), dtype=bool)
        soft_valid_16 = np.zeros((self.num_frames, self.crop_size, self.crop_size), dtype=bool)
        soft_16 = np.zeros((self.num_frames, self.crop_size, self.crop_size), dtype=np.float32)
        soft_local_16 = np.zeros((self.num_frames, self.crop_size, self.crop_size), dtype=np.float32)
        zmax_16 = np.zeros((self.num_frames, self.crop_size, self.crop_size), dtype=np.float32)
        qi_16 = np.zeros((self.num_frames, self.crop_size, self.crop_size), dtype=np.float32)
        o1_16 = np.full((self.num_frames, self.crop_size, self.crop_size), 255, dtype=np.int64)
        o3_16 = np.full((self.num_frames, self.crop_size, self.crop_size), 255, dtype=np.int64)

        v_z = v_sub & np.isfinite(zmax_sub)
        v_soft = v_sub & np.isfinite(soft_sub)
        valid_16[radar_idx] = v_sub
        soft_valid_16[radar_idx] = v_soft
        soft_16[radar_idx] = np.where(v_soft, np.clip(soft_sub, 0.0, 1.0), 0.0)
        soft_local_sub = np.zeros_like(zmax_sub, dtype=np.float32)
        if v_z.any():
            soft_local_sub[v_z] = intensity_smoothstep(zmax_sub[v_z], low_dbz=35.0, high_dbz=50.0)
        soft_local_16[radar_idx] = soft_local_sub
        zmax_16[radar_idx] = np.where(v_z, zmax_sub, 0.0)
        qi_16[radar_idx] = np.where(v_sub & np.isfinite(qi_sub), qi_sub, 0.0)
        o1_16[radar_idx] = np.where(v_sub, o1_sub, 255)
        o3_16[radar_idx] = np.where(v_sub, o3_sub, 255)

        return {
            "pixel_values": clip,
            "view_geometry": view_geom,
            "radar_frame_indices": radar_idx,
            "valid_mask": valid_16,
            "soft_valid_mask": soft_valid_16,
            "soft_target": soft_16,
            "soft_local": soft_local_16,
            "z_max_dbz": zmax_16,
            "qi_mean": qi_16,
            "ord_1px": o1_16,
            "ord_3px": o3_16,
            "clip_id": str(row["clip_id"]),
            "regime": str(row.get("regime", "unknown")),
        }
