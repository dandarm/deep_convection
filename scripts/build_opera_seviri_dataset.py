"""Build the stratified, QC-cleaned SEVIRI-OPERA dataset v1.

Outputs (outside Git, e.g. E:\\Datasets\\Deep_convection\\processed\\opera_seviri_dataset_v1_20261220):
- clutter_map_train_only.npz / clutter_map_summary.json
- view_geometry.npz (full north-up SEVIRI domain lat, lon, parallax dp_y/dp_x, cos_zenith, geom_4ch)
- targets/{train,validation,test,diagnostic}/<clip_id>.npz
- manifests/{train,validation,test,diagnostic_before_after}.csv
- protocol.json / dataset_summary.json
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta
import json
from pathlib import Path
import time
from typing import Any

import numpy as np
import pandas as pd
from pyproj import CRS, Transformer
from scipy import ndimage
import xarray as xr

from emma_gpm.opera_dataset import (
    OPERA_CELL_M,
    OPERA_LAEA_PROJ4,
    OPERA_SHAPE,
    STATUS_CLUTTER_MASKED,
    STATUS_DETECTED_VALID,
    STATUS_LOW_QI_MASKED,
    STATUS_NODATA,
    STATUS_UNDETECT_VALID,
    accumulate_clutter_stats,
    build_clip_opera_targets,
    build_legacy_mask_d_2km,
    classify_opera_pixels,
    compute_seviri_view_geometry,
    compute_soft_target_2km,
    finalize_clutter_mask,
    init_clutter_accumulators,
    northup_to_native_origin,
    orient_axes_northup_westleft,
    precompute_crop_opera_subgrid,
    read_opera_h5,
)
from emma_gpm.seviri import THERMAL_CHANNELS
from emma_gpm.seviri_clips import SeviriZarrClipReader


DEFAULT_SEVIRI_ROOT = Path(r"E:\Datasets\MSG-SEVIRI")
DEFAULT_OPERA_ROOT = Path(r"E:\Datasets\Deep_convection\raw\opera")
DEFAULT_GREEN100_DIR = Path(
    r"E:\Datasets\Deep_convection\processed\opera_event_screen_v2_qi050"
    r"\full_archive_qi_gt050_rdt_overlap_20261214\green100"
)
DEFAULT_OUTPUT_DIR = Path(
    r"E:\Datasets\Deep_convection\processed\opera_seviri_dataset_v1_20261220"
)

# 10 key diagnostic cases from green100 (1-based indices)
DIAGNOSTIC_GREEN100_INDICES = (1, 2, 3, 4, 10, 14, 15, 33, 37, 52)


def _opera_path(opera_root: Path, ts: pd.Timestamp) -> Path:
    return (
        opera_root
        / f"{ts:%Y}"
        / f"{ts:%m}"
        / f"{ts:%d}"
        / "OPERA"
        / "COMP"
        / f"OPERA@{ts:%Y%m%dT%H%M}@0@DBZH_QIND.h5"
    )


def _seviri_path(seviri_root: Path, day: pd.Timestamp) -> Path:
    return seviri_root / f"{day:%Y}" / f"{day:%Y%m%d}.zarr"


def _list_overlap_days(
    seviri_root: Path,
    opera_root: Path,
    start_date: str,
    end_date: str,
) -> list[pd.Timestamp]:
    days: list[pd.Timestamp] = []
    for day in pd.date_range(start_date, end_date, freq="D"):
        zp = _seviri_path(seviri_root, day)
        op_dir = opera_root / f"{day:%Y}" / f"{day:%m}" / f"{day:%d}" / "OPERA" / "COMP"
        if zp.exists() and op_dir.exists() and any(op_dir.glob("*DBZH_QIND.h5")):
            days.append(day)
    return days


def _is_alpine_box(lat: float, lon: float) -> bool:
    return 45.0 <= lat <= 48.0 and 6.0 <= lon <= 11.0


def _crop_iou(a: tuple[int, int], b: tuple[int, int], size: int) -> float:
    y0 = max(a[0], b[0])
    x0 = max(a[1], b[1])
    y1 = min(a[0] + size, b[0] + size)
    x1 = min(a[1] + size, b[1] + size)
    if y1 <= y0 or x1 <= x0:
        return 0.0
    inter = float((y1 - y0) * (x1 - x0))
    return inter / (2.0 * size * size - inter)


def _fast_auroc_ap(y_true: np.ndarray, y_score: np.ndarray) -> tuple[float, float, float]:
    """Compute exact tie-grouped AUROC and Average Precision (matches scikit-learn)."""
    y_true = np.asarray(y_true, dtype=bool)
    y_score = np.asarray(y_score, dtype=np.float64)
    n_pos = int(y_true.sum())
    n_neg = len(y_true) - n_pos
    if n_pos == 0 or n_neg == 0:
        return float("nan"), float("nan"), float("nan")
    order = np.argsort(-y_score, kind="mergesort")
    y_score_s = y_score[order]
    y_s = y_true[order]
    distinct_idx = np.r_[np.flatnonzero(np.diff(y_score_s)), len(y_s) - 1]
    tp = np.cumsum(y_s)[distinct_idx]
    fp = (distinct_idx + 1) - tp
    tpr = np.r_[0.0, tp / n_pos]
    fpr = np.r_[0.0, fp / n_neg]
    auroc = float(np.trapezoid(tpr, fpr)) if hasattr(np, "trapezoid") else float(np.trapz(tpr, fpr))
    recall = tpr
    precision = tp / (tp + fp)
    ap = float(np.sum((recall[1:] - recall[:-1]) * precision))
    return auroc, ap, float(n_pos / len(y_true))


def _atomic_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
    tmp.replace(path)


def build_clutter_map(
    train_days: list[pd.Timestamp],
    opera_root: Path,
    out_dir: Path,
    *,
    pairs_per_day: int = 8,
    workers: int = 3,
) -> tuple[np.ndarray, dict[str, Any]]:
    cache_npz = out_dir / "clutter_map_train_only.npz"
    cache_json = out_dir / "clutter_map_summary.json"
    if cache_npz.exists() and cache_json.exists():
        print(f"[Clutter] Reusing existing {cache_npz}", flush=True)
        with np.load(cache_npz) as d:
            cm = np.asarray(d["clutter_mask"], dtype=bool)
        summary = json.loads(cache_json.read_text(encoding="utf-8"))
        return cm, summary

    step_hours = max(1, 24 // pairs_per_day)
    hours = list(range(0, 24, step_hours))[:pairs_per_day]
    pair_paths: list[tuple[Path, Path]] = []
    for day in train_days:
        for hr in hours:
            t0 = day + timedelta(hours=int(hr))
            t1 = t0 + timedelta(minutes=15)
            p0 = _opera_path(opera_root, t0)
            p1 = _opera_path(opera_root, t1)
            if p0.exists() and p1.exists():
                pair_paths.append((p0, p1))

    print(
        f"[Clutter] Scanning {len(pair_paths)} train-only 15-min pairs "
        f"({len(pair_paths)*2} full H5 files) across {len(train_days)} days...",
        flush=True,
    )
    t_start = time.perf_counter()
    acc = init_clutter_accumulators(OPERA_SHAPE)

    def _load_pair(pp: tuple[Path, Path]):
        return read_opera_h5(pp[0]), read_opera_h5(pp[1])

    done = 0
    with ThreadPoolExecutor(max_workers=max(1, workers)) as ex:
        # Process in modest batches to keep RAM bounded
        batch_size = 24
        for i in range(0, len(pair_paths), batch_size):
            batch = pair_paths[i : i + batch_size]
            for fr0, fr1 in ex.map(_load_pair, batch):
                accumulate_clutter_stats(acc, fr0, fr1)
                done += 1
            if done % 192 == 0 or done == len(pair_paths):
                el = time.perf_counter() - t_start
                print(f"  [Clutter] {done}/{len(pair_paths)} pairs ({el:.1f}s)", flush=True)

    clutter_mask, summary = finalize_clutter_mask(acc)
    rates = summary.pop("rates")
    summary["train_days"] = len(train_days)
    summary["pairs_scanned"] = done
    summary["elapsed_seconds"] = round(time.perf_counter() - t_start, 2)
    summary["first_train_day"] = train_days[0].strftime("%Y-%m-%d")
    summary["last_train_day"] = train_days[-1].strftime("%Y-%m-%d")

    np.savez_compressed(
        cache_npz,
        clutter_mask=clutter_mask,
        n_obs=acc["n_obs"],
        n_pairs=acc["n_pairs"],
        n_ge35=acc["n_ge35"],
        n_ge45=acc["n_ge45"],
        n_stuck40=acc["n_stuck40"],
        rate_ge35=rates["rate_ge35"].astype(np.float16),
        rate_ge45=rates["rate_ge45"].astype(np.float16),
        rate_stuck40=rates["rate_stuck40"].astype(np.float16),
        rate_over75=rates["rate_over75"].astype(np.float16),
    )
    _atomic_json(cache_json, summary)
    print(
        f"[Clutter] Done in {summary['elapsed_seconds']}s: "
        f"{summary['clutter_pixels']:,} clutter px "
        f"({100*summary['clutter_fraction_of_observed']:.3f}% of {summary['active_observed_pixels']:,} active px); "
        f"over75={summary['flag_over75_pixels']:,}, stuck40={summary['flag_stuck40_pixels']:,}, ge45={summary['flag_ge45_pixels']:,}",
        flush=True,
    )
    return clutter_mask, summary


def build_view_geometry_and_candidates(
    seviri_ref_zarr: Path,
    clutter_npz_path: Path,
    out_dir: Path,
    *,
    crop_size: int = 224,
    stride: int = 64,
    min_opera_cov: float = 0.60,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    with xr.open_zarr(seviri_ref_zarr, consolidated=True) as ds:
        wkt = str(ds.attrs["projection_wkt"])
        y_raw = np.asarray(ds.y.values, dtype=np.float64)
        x_raw = np.asarray(ds.x.values, dtype=np.float64)
        ir0 = np.asarray(ds["seviri"].isel(time=0, channel=4).values, dtype=np.float32)

    y_nu, x_wl, y_flip, x_flip = orient_axes_northup_westleft(y_raw, x_raw)
    if y_flip:
        ir0 = ir0[::-1, :]
    if x_flip:
        ir0 = ir0[:, ::-1]
    H, W = len(y_nu), len(x_wl)
    sev_fin = np.isfinite(ir0)

    geom_path = out_dir / "view_geometry.npz"
    if geom_path.exists():
        print(f"[Geom] Reusing existing {geom_path}", flush=True)
        with np.load(geom_path) as d:
            geom = {k: np.asarray(d[k]) for k in d.files}
    else:
        print("[Geom] Computing exact MSG ECEF parallax & view geometry...", flush=True)
        geom = compute_seviri_view_geometry(x_wl, y_nu, wkt, ref_height_km=10.0)
        np.savez_compressed(geom_path, **geom)

    # Map full-domain SEVIRI pixel centers to OPERA native indices (for fast scoring!)
    sev_crs = CRS.from_wkt(wkt)
    tr_op = Transformer.from_crs(sev_crs, CRS.from_proj4(OPERA_LAEA_PROJ4), always_xy=True)
    xx, yy = np.meshgrid(x_wl, y_nu)
    Xop, Yop = tr_op.transform(xx, yy)
    rr = np.floor(-Yop / OPERA_CELL_M)
    cc = np.floor(Xop / OPERA_CELL_M)
    in_op = np.isfinite(rr) & np.isfinite(cc) & (rr >= 0) & (rr < OPERA_SHAPE[0]) & (cc >= 0) & (cc < OPERA_SHAPE[1])
    rr_i = np.where(in_op, rr, 0).astype(np.int32)
    cc_i = np.where(in_op, cc, 0).astype(np.int32)

    with np.load(clutter_npz_path) as cd:
        n_obs = np.asarray(cd["n_obs"])
    op_active = np.zeros((H, W), dtype=bool)
    op_active[in_op] = n_obs[rr_i[in_op], cc_i[in_op]] >= 20
    op_valid_dom = sev_fin & in_op & op_active

    candidates: list[dict[str, Any]] = []
    for y_nu0 in range(0, H - crop_size + 1, stride):
        for x_wl0 in range(0, W - crop_size + 1, stride):
            if not sev_fin[y_nu0 : y_nu0 + crop_size, x_wl0 : x_wl0 + crop_size].all():
                continue
            cov = float(op_valid_dom[y_nu0 : y_nu0 + crop_size, x_wl0 : x_wl0 + crop_size].mean())
            if cov < min_opera_cov:
                continue
            yc = y_nu0 + crop_size // 2
            xc = x_wl0 + crop_size // 2
            lat_c = float(geom["lat"][yc, xc])
            lon_c = float(geom["lon"][yc, xc])
            oy, ox = northup_to_native_origin(y_nu0, x_wl0, crop_size, H, W, y_flip, x_flip)
            candidates.append(
                {
                    "y_nu0": y_nu0,
                    "x_wl0": x_wl0,
                    "origin_y_native": oy,
                    "origin_x_native": ox,
                    "center_lat": round(lat_c, 3),
                    "center_lon": round(lon_c, 3),
                    "is_alpine": _is_alpine_box(lat_c, lon_c),
                    "opera_cov": round(cov, 3),
                }
            )

    print(
        f"[Geom] Domain ({H}x{W}), y_flip={y_flip}, x_flip={x_flip}, "
        f"candidate crops={len(candidates)} "
        f"(alpine={sum(c['is_alpine'] for c in candidates)}, extra-alpine={sum(not c['is_alpine'] for c in candidates)})",
        flush=True,
    )
    meta = {
        "wkt": wkt,
        "y_nu": y_nu,
        "x_wl": x_wl,
        "y_flip": y_flip,
        "x_flip": x_flip,
        "H": H,
        "W": W,
        "rr_i": rr_i,
        "cc_i": cc_i,
        "in_op": in_op,
        "geom": geom,
    }
    return meta, candidates


def sample_and_materialize_split(
    split_name: str,
    days: list[pd.Timestamp],
    quotas: dict[str, int],
    seviri_root: Path,
    opera_root: Path,
    out_dir: Path,
    dom: dict[str, Any],
    candidates: list[dict[str, Any]],
    clutter_mask: np.ndarray,
    *,
    seed: int = 20261220,
    crop_size: int = 224,
    alpine_pos_cap_frac: float = 0.25,
    max_windows_per_day: int = 12,
    max_per_day: dict[str, int] | None = None,
    shuffle_days: bool = True,
    subgrid_cache: dict[tuple[int, int], dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    rng = np.random.default_rng(seed)
    day_order = list(days)
    if shuffle_days:
        rng.shuffle(day_order)
    if subgrid_cache is None:
        subgrid_cache = {}

    target_dir = out_dir / "targets" / split_name
    if target_dir.exists():
        for old_npz in target_dir.glob("*.npz"):
            old_npz.unlink()
    target_dir.mkdir(parents=True, exist_ok=True)

    counts = {k: 0 for k in quotas}
    alps_pos = 0
    max_alps_pos = int(np.ceil(quotas["convective_positive"] * alpine_pos_cap_frac))
    rows: list[dict[str, Any]] = []

    y_flip = dom["y_flip"]
    x_flip = dom["x_flip"]
    rr_i = dom["rr_i"]
    cc_i = dom["cc_i"]
    in_op = dom["in_op"]
    y_nu = dom["y_nu"]
    x_wl = dom["x_wl"]
    wkt = dom["wkt"]

    radar_idx_arr = np.array([0, 3, 6, 9, 12, 15], dtype=np.int64)
    # Candidate 90-min separated starts inside a day (all end <= 23:55)
    day_starts_min = list(range(0, 24 * 60 - 75, 90))

    total_target = sum(quotas.values())
    t_start = time.perf_counter()

    for d_i, day in enumerate(day_order, 1):
            if sum(counts.values()) >= total_target:
                break
            zpath = _seviri_path(seviri_root, day)
            try:
                ds = xr.open_zarr(zpath, consolidated=True, chunks=None).sortby("time")
            except Exception as exc:
                print(f"  [{split_name}] Skip unreadable Zarr {zpath}: {exc}", flush=True)
                continue

            try:
                actual_channels = tuple(str(v) for v in ds.channel.values)
                if actual_channels != THERMAL_CHANNELS:
                    continue
                avail_times = pd.DatetimeIndex(ds.time.values)
                day_counts = {k: 0 for k in quotas}

                starts_shuf = list(day_starts_min)
                rng.shuffle(starts_shuf)
                # Filter to complete windows where all 16 SEVIRI & 6 OPERA files exist
                valid_starts: list[tuple[pd.Timestamp, np.ndarray, list[Path]]] = []
                for sm in starts_shuf:
                    st = day + timedelta(minutes=int(sm))
                    seq = pd.date_range(st, periods=16, freq="5min")
                    t_idx = avail_times.get_indexer(seq)
                    if np.any(t_idx < 0):
                        continue
                    h5s = [_opera_path(opera_root, seq[k]) for k in radar_idx_arr]
                    if all(p.exists() for p in h5s):
                        valid_starts.append((st, t_idx, h5s))
                    if len(valid_starts) >= max_windows_per_day:
                        break

                for st, t_idx, h5s in valid_starts:
                    if sum(counts.values()) >= total_target:
                        break
                    # Check which regimes still need samples (global + per-day cap)
                    need = {
                        k
                        for k, q in quotas.items()
                        if counts[k] < q
                        and (max_per_day is None or day_counts[k] < max_per_day.get(k, q))
                    }
                    if not need:
                        break

                    # Read IR108 and WV062 at the 6 synchronous frames ONCE for fast full-domain screening
                    sync_t = t_idx[radar_idx_arr]
                    ir_wv = np.asarray(
                        ds["seviri"].isel(time=sync_t, channel=[0, 4]).transpose("time", "channel", "y", "x").values,
                        dtype=np.float32,
                    )
                    if y_flip:
                        ir_wv = ir_wv[:, :, ::-1, :]
                    if x_flip:
                        ir_wv = ir_wv[:, :, :, ::-1]
                    wv_dom = ir_wv[:, 0]
                    ir_dom = ir_wv[:, 1]
                    btd_dom = wv_dom - ir_dom

                    # Read & classify the 6 OPERA H5 files in parallel ONCE on the full grid
                    # and retain the raw frames in RAM so crop materialization never re-reads H5.
                    raw_frames = []
                    op_st_list = []
                    op_z_list = []
                    def _read_and_cls(p: Path):
                        fr = read_opera_h5(p)
                        st2 = classify_opera_pixels(
                            fr.dbzh, fr.qi, fr.is_nodata, fr.is_undetect, fr.is_detected, fr.qi_valid,
                            qi_min=0.2, clutter_mask=clutter_mask,
                        )
                        return fr, st2[rr_i, cc_i], fr.dbzh[rr_i, cc_i]
                    try:
                        with ThreadPoolExecutor(max_workers=3) as hexec:
                            for fr, st_s, z_s in hexec.map(_read_and_cls, h5s):
                                raw_frames.append(fr)
                                op_st_list.append(st_s)
                                op_z_list.append(z_s)
                    except Exception as exc:
                        print(f"  [{split_name}] Skip bad OPERA window {st}: {exc}", flush=True)
                        continue

                    st_sat = np.stack(op_st_list, axis=0)
                    z_sat = np.stack(op_z_list, axis=0)
                    in_op_6 = in_op[None, :, :]
                    v_sat = in_op_6 & ((st_sat == STATUS_UNDETECT_VALID) | (st_sat == STATUS_DETECTED_VALID))
                    det_sat = in_op_6 & (st_sat == STATUS_DETECTED_VALID)
                    pos40_dom = det_sat & (z_sat >= 40.0)
                    strat_dom = det_sat & (z_sat >= 15.0) & (z_sat < 35.0)
                    cold_dom = (ir_dom < 245.0) | (btd_dom > -6.0)
                    under240_dom = ir_dom < 240.0

                    # Shuffle candidates to avoid spatial ordering bias
                    c_order = list(range(len(candidates)))
                    rng.shuffle(c_order)
                    selected_origins_in_win: list[tuple[int, int]] = []

                    for ci in c_order:
                        if not need:
                            break
                        cand = candidates[ci]
                        y0, x0 = cand["y_nu0"], cand["x_wl0"]
                        y1, x1 = y0 + crop_size, x0 + crop_size
                        # Spatial non-overlap in the same window (IoU <= 0.10)
                        if any(_crop_iou((y0, x0), prev, crop_size) > 0.10 for prev in selected_origins_in_win):
                            continue

                        v_sub = v_sat[:, y0:y1, x0:x1]
                        v_frac = float(v_sub.mean())
                        if v_frac < 0.40:
                            continue
                        n_p40 = int(pos40_dom[:, y0:y1, x0:x1].sum())
                        n_cold = int(cold_dom[:, y0:y1, x0:x1].sum())
                        strat_frac = float(strat_dom[:, y0:y1, x0:x1].sum() / max(int(v_sub.sum()), 1))
                        cold_frac = float(n_cold / max(cold_dom[:, y0:y1, x0:x1].size, 1))
                        u240_frac = float(under240_dom[:, y0:y1, x0:x1].mean())
                        p40_per_cold = float(n_p40 / max(n_cold, 1))

                        regime: str | None = None
                        if "convective_positive" in need and n_p40 >= 30 and (
                            not cand["is_alpine"] or alps_pos < max_alps_pos
                        ):
                            regime = "convective_positive"
                        else:
                            elig: list[str] = []
                            if (
                                "hard_negative" in need
                                and cold_frac >= 0.03
                                and n_p40 <= 20
                                and p40_per_cold < 0.003
                            ):
                                elig.append("hard_negative")
                            if "stratiform_moderate" in need and strat_frac >= 0.005 and n_p40 <= 25:
                                elig.append("stratiform_moderate")
                            if "clear_low" in need and u240_frac < 0.03 and n_p40 == 0 and strat_frac < 0.01:
                                elig.append("clear_low")
                            if elig:
                                regime = min(elig, key=lambda r: counts[r] / max(quotas[r], 1))

                        if regime is None:
                            continue

                        # Verify full 16-frame x 7-channel SEVIRI clip is 100% finite on the already-open Zarr
                        oy = int(cand["origin_y_native"])
                        ox = int(cand["origin_x_native"])
                        sev_crop = np.asarray(
                            ds["seviri"]
                            .isel(time=t_idx, y=slice(oy, oy + crop_size), x=slice(ox, ox + crop_size))
                            .transpose("time", "channel", "y", "x")
                            .values,
                            dtype=np.float32,
                        )
                        if sev_crop.shape != (16, 7, crop_size, crop_size) or not np.isfinite(sev_crop).all():
                            continue

                        # Materialize exact sub-pixel 3x3 targets using cached subgrid map & RAM-preloaded frames
                        key = (y0, x0)
                        sub_map = subgrid_cache.get(key)
                        if sub_map is None:
                            sub_map = precompute_crop_opera_subgrid(
                                x_wl[x0:x1], y_nu[y0:y1], wkt, subgrid=3, halo_px=20
                            )
                            subgrid_cache[key] = sub_map
                        t_dict = build_clip_opera_targets(
                            h5s,
                            sub_map,
                            clutter_mask_full=clutter_mask,
                            preloaded_full_frames=raw_frames,
                            qi_min=0.2,
                            soft_low_dbz=35.0,
                            soft_high_dbz=50.0,
                            soft_sigma_km=5.0,
                            valid_frac_min=0.5,
                            include_legacy_mask_d=False,
                        )
                        # Re-check exact subgrid counts for convective_positive consistency
                        exact_v = t_dict["valid_mask"]
                        exact_p40 = int((exact_v & (t_dict["z_max_dbz"] >= 40.0)).sum())
                        exact_lowqi = int((t_dict["status"] == STATUS_LOW_QI_MASKED).sum())
                        exact_clut = int((t_dict["status"] == STATUS_CLUTTER_MASKED).sum())
                        exact_nod = int((t_dict["status"] == STATUS_NODATA).sum())

                        if regime == "convective_positive" and exact_p40 < 20:
                            continue

                        clip_id = f"{split_name}_{st:%Y%m%dT%H%M}_y{y0:03d}_x{x0:04d}"
                        rel_path = f"targets/{split_name}/{clip_id}.npz"
                        np.savez_compressed(
                            out_dir / rel_path,
                            radar_frame_indices=radar_idx_arr,
                            radar_times=np.array([p.stem.split("@")[1] for p in h5s]),
                            **t_dict,
                        )

                        counts[regime] += 1
                        day_counts[regime] += 1
                        if regime == "convective_positive" and cand["is_alpine"]:
                            alps_pos += 1
                        if counts[regime] >= quotas[regime] or (
                            max_per_day is not None and day_counts[regime] >= max_per_day.get(regime, quotas[regime])
                        ):
                            need.discard(regime)
                        selected_origins_in_win.append((y0, x0))

                        rows.append(
                            {
                                "clip_id": clip_id,
                                "split": split_name,
                                "regime": regime,
                                "start_time": st.isoformat(),
                                "end_time": (st + timedelta(minutes=75)).isoformat(),
                                "y_nu0": y0,
                                "x_wl0": x0,
                                "origin_y_native": cand["origin_y_native"],
                                "origin_x_native": cand["origin_x_native"],
                                "center_lat": cand["center_lat"],
                                "center_lon": cand["center_lon"],
                                "is_alpine": cand["is_alpine"],
                                "valid_frac_mean": round(float(exact_v.mean()), 4),
                                "pos40_px": exact_p40,
                                "pos35_px": int((exact_v & (t_dict["z_max_dbz"] >= 35.0)).sum()),
                                "pos50_px": int((exact_v & (t_dict["z_max_dbz"] >= 50.0)).sum()),
                                "low_qi_px": exact_lowqi,
                                "clutter_px": exact_clut,
                                "nodata_px": exact_nod,
                                "cold_frac": round(cold_frac, 4),
                                "strat_frac": round(strat_frac, 4),
                                "target_relpath": rel_path,
                            }
                        )
            finally:
                ds.close()

            if d_i % 5 == 0 or sum(counts.values()) >= total_target:
                el = time.perf_counter() - t_start
                print(f"  [{split_name}] day {d_i}/{len(day_order)} ({day:%Y-%m-%d}) | counts={counts} | alps_pos={alps_pos}/{max_alps_pos} | {el:.1f}s", flush=True)

    df = pd.DataFrame(rows)
    man_path = out_dir / "manifests" / f"{split_name}.csv"
    man_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(man_path, index=False)
    print(f"[{split_name}] Saved {len(df)} clips to {man_path} in {time.perf_counter()-t_start:.1f}s", flush=True)
    return rows


def build_diagnostic_before_after(
    green100_dir: Path,
    seviri_root: Path,
    opera_root: Path,
    out_dir: Path,
    dom: dict[str, Any],
    clutter_mask: np.ndarray,
    *,
    crop_size: int = 224,
) -> list[dict[str, Any]]:
    sel = json.loads((green100_dir / "selection.json").read_text(encoding="utf-8"))["videos"]
    man_path = out_dir / "manifests" / "diagnostic_before_after.csv"
    target_dir = out_dir / "targets" / "diagnostic"
    if man_path.exists() and len(list(target_dir.glob("*.npz"))) >= len(DIAGNOSTIC_GREEN100_INDICES):
        print(f"[Diag] Reusing existing {man_path}", flush=True)
        return pd.read_csv(man_path).to_dict(orient="records")
    target_dir.mkdir(parents=True, exist_ok=True)

    sev_crs = CRS.from_wkt(dom["wkt"])
    tr_to_geos = Transformer.from_crs("EPSG:4326", sev_crs, always_xy=True)
    y_nu = dom["y_nu"]
    x_wl = dom["x_wl"]
    H, W = dom["H"], dom["W"]
    radar_idx_arr = np.array([0, 3, 6, 9, 12, 15], dtype=np.int64)

    reader = SeviriZarrClipReader(seviri_root, num_frames=16, cadence_minutes=5, crop_size=crop_size)
    rows: list[dict[str, Any]] = []
    try:
        for idx in DIAGNOSTIC_GREEN100_INDICES:
            v = sel[idx - 1]
            eid = v["event_id"]
            st = pd.Timestamp(v["start"])
            se = v["source_event"]
            lat_c = float(se["latitude"])
            lon_c = float(se["longitude"])
            gx, gy = tr_to_geos.transform(lon_c, lat_c)
            row_c = int(np.argmin(np.abs(y_nu - gy)))
            col_c = int(np.argmin(np.abs(x_wl - gx)))
            y0 = int(np.clip(row_c - crop_size // 2, 0, H - crop_size))
            x0 = int(np.clip(col_c - crop_size // 2, 0, W - crop_size))
            oy, ox = northup_to_native_origin(y0, x0, crop_size, H, W, dom["y_flip"], dom["x_flip"])

            seq = pd.date_range(st, periods=16, freq="5min")
            h5s = [_opera_path(opera_root, seq[k]) for k in radar_idx_arr]
            if not all(p.exists() for p in h5s):
                print(f"  [Diag] Missing H5 for {idx:03d} {eid}", flush=True)
                continue
            try:
                _ = reader.load(st.isoformat(), origin_y=oy, origin_x=ox)
            except Exception as exc:
                print(f"  [Diag] Incomplete SEVIRI clip for {idx:03d} {eid}: {exc}", flush=True)
                continue

            sub_map = precompute_crop_opera_subgrid(
                x_wl[x0 : x0 + crop_size], y_nu[y0 : y0 + crop_size], dom["wkt"], subgrid=3, halo_px=20
            )
            t_dict = build_clip_opera_targets(
                h5s,
                sub_map,
                clutter_mask_full=clutter_mask,
                qi_min=0.2,
                soft_low_dbz=35.0,
                soft_high_dbz=50.0,
                soft_sigma_km=5.0,
                valid_frac_min=0.5,
                include_legacy_mask_d=True,
            )
            clip_id = f"diag_{idx:03d}_{eid}"
            rel_path = f"targets/diagnostic/{clip_id}.npz"
            np.savez_compressed(
                out_dir / rel_path,
                radar_frame_indices=radar_idx_arr,
                radar_times=np.array([p.stem.split("@")[1] for p in h5s]),
                **t_dict,
            )
            ev_v = t_dict["valid_mask"]
            legacy_px = int(t_dict["legacy_mask_d"].sum())
            new_p40 = int((ev_v & (t_dict["z_max_dbz"] >= 40.0)).sum())
            new_lowqi = int((t_dict["status"] == STATUS_LOW_QI_MASKED).sum())
            new_clut = int((t_dict["status"] == STATUS_CLUTTER_MASKED).sum())
            rows.append(
                {
                    "clip_id": clip_id,
                    "green100_idx": idx,
                    "event_id": eid,
                    "split": "diagnostic",
                    "regime": "before_after",
                    "start_time": st.isoformat(),
                    "end_time": (st + timedelta(minutes=75)).isoformat(),
                    "y_nu0": y0,
                    "x_wl0": x0,
                    "origin_y_native": oy,
                    "origin_x_native": ox,
                    "center_lat": round(lat_c, 3),
                    "center_lon": round(lon_c, 3),
                    "is_alpine": _is_alpine_box(lat_c, lon_c),
                    "legacy_mask_d_px": legacy_px,
                    "new_pos40_px": new_p40,
                    "new_low_qi_masked_px": new_lowqi,
                    "new_clutter_masked_px": new_clut,
                    "valid_frac_mean": round(float(ev_v.mean()), 4),
                    "target_relpath": rel_path,
                }
            )
            print(f"  [Diag] {idx:03d} {eid}: legacy_D={legacy_px:,} px -> new_pos40(QI>0.2)={new_p40:,} px | lowQI_masked={new_lowqi:,} | clutter_masked={new_clut:,}", flush=True)
    finally:
        reader.close()

    df = pd.DataFrame(rows)
    man_path = out_dir / "manifests" / "diagnostic_before_after.csv"
    man_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(man_path, index=False)
    return rows


def evaluate_before_after_on_val_test(
    out_dir: Path,
    seviri_root: Path,
    crop_size: int = 224,
) -> dict[str, Any]:
    """Compare parameter-free BTD separability on legacy unmasked QI>0.5 vs new masked QI>0.2."""
    dfs = [
        pd.read_csv(out_dir / "manifests" / "validation.csv"),
        pd.read_csv(out_dir / "manifests" / "test.csv"),
    ]
    df = pd.concat(dfs, ignore_index=True)
    reader = SeviriZarrClipReader(seviri_root, num_frames=16, cadence_minutes=5, crop_size=crop_size)
    # Sample every 4th pixel spatially for fast exact metric computation
    btd_all, v02_all, y40_02_all, y35_02_all, y40_05_unm_all, y40_05_m_all, v05_all = [], [], [], [], [], [], []
    y40_3px_all = []
    try:
        for _, row in df.iterrows():
            clip = reader.load(
                row["start_time"],
                origin_y=int(row["origin_y_native"]),
                origin_x=int(row["origin_x_native"]),
            )
            with np.load(out_dir / str(row["target_relpath"])) as td:
                ridx = np.asarray(td["radar_frame_indices"], dtype=np.int64)
                v = np.asarray(td["valid_mask"], dtype=bool)
                st = np.asarray(td["status"], dtype=np.uint8)
                zmax = np.asarray(td["z_max_dbz"], dtype=np.float32)
                qi = np.asarray(td["qi_mean"], dtype=np.float32)
                o3 = np.asarray(td["ord_3px"], dtype=np.uint8)
            btd = (clip[ridx, 0] - clip[ridx, 4])[:, ::4, ::4].ravel()
            v_s = v[:, ::4, ::4].ravel()
            st_s = st[:, ::4, ::4].ravel()
            z_s = zmax[:, ::4, ::4].ravel()
            q_s = qi[:, ::4, ::4].ravel()
            o3_s = o3[:, ::4, ::4].ravel()
            nod_s = st_s == STATUS_NODATA

            v05_s = v_s & ((st_s == STATUS_UNDETECT_VALID) | (q_s > 0.5))
            y40_02 = v_s & np.isfinite(z_s) & (z_s >= 40.0)
            y35_02 = v_s & np.isfinite(z_s) & (z_s >= 35.0)
            y40_05 = v05_s & np.isfinite(z_s) & (z_s >= 40.0)
            y40_3px = v_s & (o3_s >= 2) & (o3_s != 255)

            # Store arrays
            btd_all.append(btd)
            v02_all.append(v_s)
            v05_all.append(v05_s)
            y40_02_all.append(y40_02)
            y35_02_all.append(y35_02)
            y40_05_m_all.append(y40_05)
            # Unmasked excludes only nodata (treats low-QI detected as 0)
            y40_05_unm_all.append((~nod_s) & y40_05)
            y40_3px_all.append((~nod_s, y40_3px))
    finally:
        reader.close()

    btd = np.concatenate(btd_all)
    v02 = np.concatenate(v02_all)
    v05 = np.concatenate(v05_all)
    y40_02 = np.concatenate(y40_02_all)
    y35_02 = np.concatenate(y35_02_all)
    y40_05 = np.concatenate(y40_05_m_all)
    not_nod = np.concatenate([x[0] for x in y40_3px_all])
    y40_3px = np.concatenate([x[1] for x in y40_3px_all])

    results = {}
    for name, mask, targ in [
        ("legacy_unmasked_qi050_z40_1px", not_nod, y40_05),
        ("new_masked_qi050_z40_1px", v05, y40_05),
        ("new_masked_qi020_z40_1px", v02, y40_02),
        ("new_masked_qi020_z35_1px", v02, y35_02),
        ("new_masked_qi020_z40_3px", v02, y40_3px),
    ]:
        auc, ap, prev = _fast_auroc_ap(targ[mask], btd[mask])
        results[name] = {
            "prevalence": round(prev, 5),
            "btd_auroc": round(auc, 4),
            "btd_ap": round(ap, 4),
            "btd_lift": round(ap / prev, 2) if prev > 0 else None,
            "n_samples": int(mask.sum()),
        }
        print(f"  [Eval {name:<32}] prev={100*prev:5.2f}% | BTD AUC={auc:.3f} | AP={ap:.3f} (lift={ap/max(prev,1e-9):.1f}x)", flush=True)
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Build stratified QC-cleaned SEVIRI-OPERA dataset v1")
    parser.add_argument("--seviri-root", type=Path, default=DEFAULT_SEVIRI_ROOT)
    parser.add_argument("--opera-root", type=Path, default=DEFAULT_OPERA_ROOT)
    parser.add_argument("--green100-dir", type=Path, default=DEFAULT_GREEN100_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--clutter-pairs-per-day", type=int, default=8)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--seed", type=int, default=20261220)
    parser.add_argument("--only-diagnostic", action="store_true")
    args = parser.parse_args()

    out_dir: Path = args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    train_days = _list_overlap_days(args.seviri_root, args.opera_root, "2022-05-01", "2022-08-22")
    val_days = _list_overlap_days(args.seviri_root, args.opera_root, "2022-08-25", "2022-09-11")
    test_days_2022 = _list_overlap_days(args.seviri_root, args.opera_root, "2022-09-15", "2022-09-30")
    test_days_2023 = _list_overlap_days(args.seviri_root, args.opera_root, "2023-09-05", "2023-09-10")
    rng_test = np.random.default_rng(args.seed + 3)
    rng_test.shuffle(test_days_2022)
    rng_test.shuffle(test_days_2023)
    test_days: list[pd.Timestamp] = []
    i22 = i23 = 0
    while i23 < len(test_days_2023) or i22 < len(test_days_2022):
        if i23 < len(test_days_2023):
            test_days.append(test_days_2023[i23])
            i23 += 1
        for _ in range(2):
            if i22 < len(test_days_2022):
                test_days.append(test_days_2022[i22])
                i22 += 1
    print(f"[Splits] train={len(train_days)} days, val={len(val_days)} days, test={len(test_days)} days (48h embargoes)", flush=True)

    # Phase A: Training-only climatological clutter map
    clutter_mask, clutter_summary = build_clutter_map(
        train_days, args.opera_root, out_dir, pairs_per_day=args.clutter_pairs_per_day, workers=args.workers
    )

    # Phase B: View geometry & candidate lattice
    ref_zarr = _seviri_path(args.seviri_root, train_days[len(train_days) // 2])
    dom, candidates = build_view_geometry_and_candidates(
        ref_zarr, out_dir / "clutter_map_train_only.npz", out_dir, crop_size=224, stride=64, min_opera_cov=0.60
    )

    # Phase D: Diagnostic Before/After on the 10 key green100 events (run early / reusable)
    diag_rows = build_diagnostic_before_after(
        args.green100_dir, args.seviri_root, args.opera_root, out_dir, dom, clutter_mask, crop_size=224
    )
    if args.only_diagnostic:
        print(f"[DONE] Diagnostic Before/After ready ({len(diag_rows)} cases) at {out_dir}", flush=True)
        return

    # Phase C: Stratified clip sampling & target materialization (40/30/20/10)
    train_quotas = {"convective_positive": 320, "hard_negative": 240, "stratiform_moderate": 160, "clear_low": 80}
    val_quotas = {"convective_positive": 72, "hard_negative": 54, "stratiform_moderate": 36, "clear_low": 18}
    test_quotas = {"convective_positive": 72, "hard_negative": 54, "stratiform_moderate": 36, "clear_low": 18}

    train_max_per_day = {"convective_positive": 12, "hard_negative": 10, "stratiform_moderate": 8, "clear_low": 4}
    val_max_per_day = {"convective_positive": 12, "hard_negative": 10, "stratiform_moderate": 8, "clear_low": 5}
    test_max_per_day = {"convective_positive": 10, "hard_negative": 8, "stratiform_moderate": 6, "clear_low": 4}

    subgrid_cache: dict[tuple[int, int], dict[str, Any]] = {}
    tr_rows = sample_and_materialize_split(
        "train", train_days, train_quotas, args.seviri_root, args.opera_root, out_dir, dom, candidates, clutter_mask,
        seed=args.seed + 1, max_windows_per_day=4, max_per_day=train_max_per_day,
        shuffle_days=True, subgrid_cache=subgrid_cache,
    )
    va_rows = sample_and_materialize_split(
        "validation", val_days, val_quotas, args.seviri_root, args.opera_root, out_dir, dom, candidates, clutter_mask,
        seed=args.seed + 2, max_windows_per_day=6, max_per_day=val_max_per_day,
        shuffle_days=True, subgrid_cache=subgrid_cache,
    )
    te_rows = sample_and_materialize_split(
        "test", test_days, test_quotas, args.seviri_root, args.opera_root, out_dir, dom, candidates, clutter_mask,
        seed=args.seed + 3, max_windows_per_day=6, max_per_day=test_max_per_day,
        shuffle_days=False, subgrid_cache=subgrid_cache,
    )

    # Phase E: Quantitative verification on Val + Test
    print("[Eval] Computing Before vs After BTD separability on Validation + Test...", flush=True)
    eval_metrics = evaluate_before_after_on_val_test(out_dir, args.seviri_root, crop_size=224)

    def _split_summary(srows: list[dict[str, Any]]) -> dict[str, Any]:
        if not srows:
            return {"count": 0}
        df = pd.DataFrame(srows)
        pos = df[df["regime"] == "convective_positive"]
        return {
            "count": len(df),
            "distinct_dates": int(df["start_time"].astype(str).str[:10].nunique()),
            "distinct_start_times": int(df["start_time"].astype(str).nunique()),
            "regimes": df["regime"].value_counts().to_dict(),
            "alpine_all_frac": round(float(df["is_alpine"].mean()), 4),
            "alpine_pos_frac": round(float(pos["is_alpine"].mean()), 4) if len(pos) else 0.0,
            "valid_frac_mean": round(float(df["valid_frac_mean"].mean()), 4),
            "total_pos40_px": int(df["pos40_px"].sum()),
            "total_low_qi_px": int(df["low_qi_px"].sum()),
            "total_clutter_px": int(df["clutter_px"].sum()),
            "total_nodata_px": int(df["nodata_px"].sum()),
            "years": pd.to_datetime(df["start_time"]).dt.year.value_counts().sort_index().to_dict(),
        }

    protocol = {
        "dataset_version": "opera_seviri_dataset_v1_20261220",
        "seed": args.seed,
        "seviri_root": str(args.seviri_root),
        "opera_root": str(args.opera_root),
        "channels": list(THERMAL_CHANNELS),
        "crop_size": 224,
        "num_frames": 16,
        "cadence_minutes": 5,
        "radar_frame_indices": [0, 3, 6, 9, 12, 15],
        "qi_min": 0.2,
        "dbz_range_valid": [-100.0, 75.0],
        "soft_target": {"low_dbz": 35.0, "high_dbz": 50.0, "sigma_km": 5.0, "min_coverage": 0.75},
        "subgrid": 3,
        "valid_frac_min": 0.5,
        "splits": {
            "train": {"start": "2022-05-01", "end": "2022-08-22", "days": len(train_days)},
            "embargo_1": {"start": "2022-08-23", "end": "2022-08-24"},
            "validation": {"start": "2022-08-25", "end": "2022-09-11", "days": len(val_days)},
            "embargo_2": {"start": "2022-09-12", "end": "2022-09-13"},
            "test": {"periods": [["2022-09-15", "2022-09-30"], ["2023-09-05", "2023-09-10"]], "days": len(test_days)},
        },
        "alpine_pos_cap_frac": 0.25,
        "quotas": {"train": train_quotas, "validation": val_quotas, "test": test_quotas},
        "note": "No RDT labels used for sampling. Pretraining SSL manifests remain completely untouched.",
    }
    summary = {
        "created_utc": datetime.utcnow().isoformat() + "Z",
        "clutter": clutter_summary,
        "splits": {
            "train": _split_summary(tr_rows),
            "validation": _split_summary(va_rows),
            "test": _split_summary(te_rows),
        },
        "diagnostic_count": len(diag_rows),
        "val_test_btd_comparison": eval_metrics,
        "candidate_crops_count": len(candidates),
    }
    _atomic_json(out_dir / "protocol.json", protocol)
    _atomic_json(out_dir / "dataset_summary.json", summary)
    print(f"[DONE] Dataset ready at {out_dir}", flush=True)


if __name__ == "__main__":
    main()
