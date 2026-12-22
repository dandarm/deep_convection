"""Render the publication-grade OPERA-SEVIRI v2 comparison gallery.

Implements the exact v2 8-state classification and dual support (A vs B) specified in
``docs/OPERA_SEVIRI_V2_DATASET_SPEC.md`` across 20 curated cases and 7 radar steps
``[t0-75m, ..., t0, t0+15m]``:

  (a) SEVIRI radiometric input (dropdown: WV 6.2 - IR 10.8  <->  IR 10.8 um; at t0 for future frame)
  (b) Nucleo 50 — legacy binary hysteresis mask (QI > 0.5, 50/40 dBZ)
  (c) Continuo A (QI > 0.05) — continuous OPERA DBZH from 0 dBZ, post-clutter & anti-stuck
  (d) Continuo B (+ QI=0) — continuous OPERA DBZH from 0 dBZ admitting numeric QI==0,
      with dashed contour around recovered footprints R = B \\ A

A second dropdown switches panels (c) and (d) between ``z_max`` (3x3 footprint peak) and
``z_mean`` (3x3 footprint positive mean). Valid ``undetect`` stays transparent over IR 10.8;
unobserved / QC-excluded cells (``~valid_mask``) receive a subtle neutral slate wash so
blind spots are never confused with dry sky.

Outputs standalone 170-DPI PNGs, matching H.264 MP4 animations, a publication summary chart,
and ``gallery_v2/index.html``.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import subprocess

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm, LinearSegmentedColormap, ListedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np
import pandas as pd
from PIL import Image
from scipy import ndimage
import xarray as xr

from emma_gpm.opera_dataset import (
    OperaRawFrame,
    build_legacy_mask_d_2km,
    precompute_crop_opera_subgrid,
    read_opera_h5,
)
from emma_gpm.seviri_clips import SeviriZarrClipReader


DEFAULT_DATASET_DIR = Path(
    r"E:\Datasets\Deep_convection\processed\opera_seviri_dataset_v1_20261220"
)
DEFAULT_SEVIRI_ROOT = Path(r"E:\Datasets\MSG-SEVIRI")

# Explicit v2 8-state native OPERA status codes (docs/OPERA_SEVIRI_V2_DATASET_SPEC.md)
V2_NODATA = 0
V2_UNDETECT_VALID = 1
V2_DETECTED_QI_POS = 2
V2_DETECTED_QI_ZERO = 3
V2_CLUTTER_MASKED = 4
V2_ANOMALOUS_MASKED = 5
V2_BORDER_UNDETECT_MASKED = 6
V2_DETECTED_QI_INVALID = 7

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "axes.edgecolor": "#1e293b",
        "axes.linewidth": 0.75,
    }
)

# Continuous radar scale starting explicitly at 0 dBZ
DBZH_BOUNDS = [0, 5, 10, 15, 20, 25, 30, 35, 40, 45, 50, 55, 60, 75]
DBZH_COLORS = ListedColormap(
    [
        "#bae6fd",  #  0-5  dBZ (very soft light blue)
        "#38bdf8",  #  5-10 dBZ
        "#0284c7",  # 10-15 dBZ
        "#34d399",  # 15-20 dBZ
        "#16a34a",  # 20-25 dBZ
        "#a3e635",  # 25-30 dBZ
        "#facc15",  # 30-35 dBZ
        "#fb923c",  # 35-40 dBZ
        "#f97316",  # 40-45 dBZ
        "#ef4444",  # 45-50 dBZ
        "#be123c",  # 50-55 dBZ
        "#9333ea",  # 55-60 dBZ
        "#e879f9",  # 60-75 dBZ
    ]
)
DBZH_NORM = BoundaryNorm(DBZH_BOUNDS, len(DBZH_BOUNDS) - 1, clip=True)

BTD_CMAP = LinearSegmentedColormap.from_list(
    "btd_pub",
    [
        (0.00, "#0f172a"),
        (0.36, "#3b6ea5"),
        (0.61, "#94c5d8"),
        (0.79, "#f8fafc"),
        (0.89, "#fb923c"),
        (1.00, "#b91c1c"),
    ],
)

NODATA_RGBA = (0.39, 0.45, 0.55, 0.36)  # subtle slate wash for ~valid_mask


def _opera_h5_path(opera_root: Path, ts: pd.Timestamp) -> Path:
    return (
        opera_root
        / f"{ts:%Y}"
        / f"{ts:%m}"
        / f"{ts:%d}"
        / "OPERA"
        / "COMP"
        / f"OPERA@{ts:%Y%m%dT%H%M}@0@DBZH_QIND.h5"
    )


def _add_scalebar(ax: plt.Axes, cos_z: float, cs: int = 224, bar_km: float = 100.0) -> None:
    """Draw a minimal horizontal 100 km scale bar in the bottom-left corner."""
    px_km = 3.0 / max(float(np.sqrt(max(cos_z, 0.25))), 0.5)
    bar_px = bar_km / px_km
    x0, y0 = 12.0, cs - 14.0
    ax.plot([x0, x0 + bar_px], [y0, y0], color="#ffffff", lw=2.4, solid_capstyle="butt")
    ax.plot([x0, x0 + bar_px], [y0, y0], color="#0f172a", lw=0.8, solid_capstyle="butt")
    ax.text(
        x0 + bar_px / 2.0,
        y0 - 4.5,
        f"{int(bar_km)} km",
        color="#ffffff",
        fontsize=7.5,
        fontweight="bold",
        ha="center",
        va="bottom",
        bbox=dict(boxstyle="round,pad=0.14", fc="#0f172a", alpha=0.65, ec="none"),
    )


def classify_opera_frame_2km_v2(
    fr: OperaRawFrame,
    clutter_crop: np.ndarray | None,
    *,
    qi_pos_min: float = 0.05,
    dbz_min: float = -32.0,
    dbz_max: float = 75.0,
    border_nodata_size: int = 5,
    border_nodata_max_frac: float = 0.25,
) -> np.ndarray:
    """Classify a native 2 km OPERA crop into the 8 explicit v2 status codes."""
    shape = fr.dbzh.shape
    st = np.full(shape, V2_NODATA, dtype=np.uint8)
    nod = np.asarray(fr.is_nodata, dtype=bool)
    und = np.asarray(fr.is_undetect, dtype=bool) & (~nod)
    det = np.asarray(fr.is_detected, dtype=bool) & (~nod) & (~und)
    qok = np.asarray(fr.qi_valid, dtype=bool) & np.isfinite(fr.qi)

    st[und] = V2_UNDETECT_VALID
    if border_nodata_size > 1 and nod.any() and und.any():
        nod_frac = ndimage.uniform_filter(
            nod.astype(np.float32), size=int(border_nodata_size), mode="nearest"
        )
        st[und & (nod_frac > float(border_nodata_max_frac))] = V2_BORDER_UNDETECT_MASKED

    anom = det & ((~np.isfinite(fr.dbzh)) | (fr.dbzh < dbz_min) | (fr.dbzh > dbz_max))
    det_phys = det & (~anom)

    st[anom] = V2_ANOMALOUS_MASKED
    st[det_phys & (~qok)] = V2_DETECTED_QI_INVALID
    st[det_phys & qok & (fr.qi > qi_pos_min)] = V2_DETECTED_QI_POS
    st[det_phys & qok & (fr.qi <= qi_pos_min)] = V2_DETECTED_QI_ZERO

    if clutter_crop is not None:
        st[np.asarray(clutter_crop, dtype=bool) & (~nod)] = V2_CLUTTER_MASKED
    return st


def build_v2_dual_targets(
    h5_paths: list[Path],
    sub_map: dict,
    clutter_mask_full: np.ndarray,
    *,
    qi_pos_min: float = 0.05,
    valid_frac_min: float = 0.5,
) -> dict[str, np.ndarray]:
    """Build exact v2 Support A, Support B, Nucleo 50, and confidence arrays over 7 steps."""
    r0, r1, c0, c1 = sub_map["bounds"]
    clutter_crop = np.asarray(clutter_mask_full[r0:r1, c0:c1], dtype=bool)
    n_t = len(h5_paths)
    crop_h, crop_w = sub_map["crop_shape"]
    rr_f = sub_map["rr_rel"].reshape(crop_h, crop_w, -1)
    cc_f = sub_map["cc_rel"].reshape(crop_h, crop_w, -1)
    inside_f = sub_map["inside"].reshape(crop_h, crop_w, -1)
    sub_k = rr_f.shape[-1]
    center_idx = sub_k // 2

    frames = [read_opera_h5(p, bounds=(r0, r1, c0, c1)) for p in h5_paths]
    statuses = [
        classify_opera_frame_2km_v2(fr, clutter_crop, qi_pos_min=qi_pos_min)
        for fr in frames
    ]

    # Temporal anti-stuck QC across all 7 native frames (applies to both QI>0.05 and QI==0)
    if n_t >= 4:
        z_stack = np.stack([fr.dbzh for fr in frames], axis=0)
        det_stack = np.stack(
            [(st == V2_DETECTED_QI_POS) | (st == V2_DETECTED_QI_ZERO) for st in statuses],
            axis=0,
        )
        high_det = det_stack & np.isfinite(z_stack) & (z_stack >= 30.0)
        all_high = high_det.all(axis=0)
        if all_high.any():
            with np.errstate(all="ignore"):
                z_range = np.nanmax(z_stack, axis=0) - np.nanmin(z_stack, axis=0)
            stuck = all_high & np.isfinite(z_range) & (z_range < 0.25)
            if stuck.any():
                for t in range(n_t):
                    statuses[t][stuck] = V2_CLUTTER_MASKED

    out: dict[str, np.ndarray] = {}
    for s in ("A", "B"):
        out[f"valid_{s}"] = np.zeros((n_t, crop_h, crop_w), dtype=bool)
        out[f"z_max_{s}"] = np.full((n_t, crop_h, crop_w), np.nan, dtype=np.float32)
        out[f"z_mean_{s}"] = np.full((n_t, crop_h, crop_w), np.nan, dtype=np.float32)
        out[f"pure_und_{s}"] = np.zeros((n_t, crop_h, crop_w), dtype=bool)
    out["has_qi_pos_B"] = np.zeros((n_t, crop_h, crop_w), dtype=bool)
    out["frac_qi_zero_B"] = np.full((n_t, crop_h, crop_w), np.nan, dtype=np.float32)
    out["legacy_d"] = np.zeros((n_t, crop_h, crop_w), dtype=bool)

    for t, (fr, st2) in enumerate(zip(frames, statuses)):
        sub_st = np.where(inside_f, st2[rr_f, cc_f], V2_NODATA)
        sub_z = np.where(inside_f, fr.dbzh[rr_f, cc_f], np.nan)

        sub_und = inside_f & (sub_st == V2_UNDETECT_VALID)
        sub_pos = inside_f & (sub_st == V2_DETECTED_QI_POS)
        sub_zero = inside_f & (sub_st == V2_DETECTED_QI_ZERO)

        for label, sub_det in (("A", sub_pos), ("B", sub_pos | sub_zero)):
            sub_v = sub_und | sub_det
            v_cnt = sub_v.sum(axis=-1)
            cell_v = (v_cnt / float(sub_k)) >= valid_frac_min
            has_det = sub_det.any(axis=-1)
            pure_und = cell_v & (~has_det)

            z_sub_val = np.where(sub_det, sub_z, np.where(sub_und, -32.0, np.nan))
            z_fill = np.where(np.isfinite(z_sub_val), z_sub_val, -999.0)
            zmax = z_fill.max(axis=-1)
            zmax_arr = np.where(cell_v & (zmax > -500.0), zmax, np.nan).astype(np.float32)

            z_pos_sub = np.where(sub_det & np.isfinite(sub_z), np.clip(sub_z, 0.0, 75.0), 0.0)
            zmean_arr = np.where(
                cell_v, z_pos_sub.sum(axis=-1) / np.maximum(v_cnt, 1).astype(np.float32), np.nan
            ).astype(np.float32)

            out[f"valid_{label}"][t] = cell_v
            out[f"z_max_{label}"][t] = zmax_arr
            out[f"z_mean_{label}"][t] = zmean_arr
            out[f"pure_und_{label}"][t] = pure_und

            if label == "B":
                out["has_qi_pos_B"][t] = cell_v & sub_pos.any(axis=-1)
                out["frac_qi_zero_B"][t] = np.where(
                    cell_v, sub_zero.sum(axis=-1) / np.maximum(v_cnt, 1).astype(np.float32), np.nan
                ).astype(np.float32)

        ld2 = build_legacy_mask_d_2km(
            fr.dbzh, fr.qi, fr.is_nodata, fr.is_undetect, fr.is_detected, fr.qi_valid
        )
        out["legacy_d"][t] = inside_f[..., center_idx] & ld2[rr_f[..., center_idx], cc_f[..., center_idx]]

    return out


def select_v2_cases(dataset_dir: Path, opera_root: Path) -> pd.DataFrame:
    """Select 20 curated cases with all 7 radar files [t0-75m .. t0, t0+15m] available."""
    diag = pd.read_csv(dataset_dir / "manifests" / "diagnostic_before_after.csv")
    diag_pick = diag[diag["green100_idx"].isin([1, 2, 3, 4, 14, 15, 33, 37, 52])].copy()
    diag_pick["category"] = np.where(
        diag_pick["green100_idx"] == 3, "clutter_control", "convective"
    )

    dfs = [pd.read_csv(dataset_dir / "manifests" / f"{sp}.csv") for sp in ("test", "validation", "train")]
    pool = pd.concat(dfs, ignore_index=True)
    pool["year"] = pd.to_datetime(pool["start_time"]).dt.year
    pool["day"] = pool["start_time"].astype(str).str[:10]

    def _ok7(start_iso: str) -> bool:
        seq = pd.date_range(pd.Timestamp(start_iso), periods=7, freq="15min")
        return all(_opera_h5_path(opera_root, t).is_file() for t in seq)

    pool = pool[pool["start_time"].map(_ok7)].copy()
    diag_pick = diag_pick[diag_pick["start_time"].map(_ok7)].copy()

    picked_extra = []
    seen_days: set[str] = set()
    used: set[str] = set()

    def _take(sub: pd.DataFrame, n: int, cat: str, sort_col: str = "pos40_px") -> None:
        for _, r in sub.sort_values(sort_col, ascending=False).iterrows():
            cid = str(r["clip_id"])
            if cid in used or r["day"] in seen_days:
                continue
            used.add(cid)
            seen_days.add(str(r["day"]))
            rec = r.copy()
            rec["category"] = cat
            picked_extra.append(rec)
            n -= 1
            if n <= 0:
                break

    conv_na = pool[(pool["regime"] == "convective_positive") & (~pool["is_alpine"])]
    _take(conv_na[(conv_na["split"] == "test") & (conv_na["year"] == 2023)], 2, "convective")
    _take(conv_na[(conv_na["split"].isin(["test", "validation"])) & (conv_na["year"] == 2022)], 3, "convective")
    _take(conv_na[conv_na["split"] == "train"], 3, "convective")

    vt = pool[pool["split"].isin(["test", "validation"])]
    _take(vt[vt["regime"] == "stratiform_moderate"], 2, "stratiform", sort_col="pos40_px")
    _take(vt[vt["regime"] == "hard_negative"], 1, "clutter_control", sort_col="cold_frac")

    extra_df = pd.DataFrame(picked_extra)
    cols = [
        "clip_id", "split", "start_time", "end_time", "y_nu0", "x_wl0",
        "origin_y_native", "origin_x_native", "center_lat", "center_lon", "category",
    ]
    return pd.concat([diag_pick[cols], extra_df[cols]], ignore_index=True)


def _draw_continuous_panel(
    ax: plt.Axes,
    ir: np.ndarray,
    z_field: np.ndarray,
    valid: np.ndarray,
    pure_und: np.ndarray,
    *,
    is_mean: bool,
    title: str,
    title_color: str,
    contour_mask: np.ndarray | None = None,
    cax: plt.Axes | None = None,
    fig: plt.Figure | None = None,
) -> plt.colorbar:
    cs = ir.shape[0]
    ax.imshow(ir, origin="upper", interpolation="nearest", cmap="gray_r", vmin=205, vmax=285, alpha=0.52)

    # Subtle slate wash for unobserved / QC-excluded cells (~valid_mask)
    nod_rgba = np.zeros((cs, cs, 4), dtype=np.float32)
    nod_rgba[~valid] = NODATA_RGBA
    ax.imshow(nod_rgba, origin="upper", interpolation="nearest")

    # Continuous reflectivity strictly from 0 dBZ (pure undetect remains transparent IR)
    if is_mean:
        show = valid & (~pure_und) & np.isfinite(z_field) & (z_field > 0.0)
    else:
        show = valid & (~pure_und) & np.isfinite(z_field) & (z_field >= 0.0)
    z_plot = np.where(show, np.clip(z_field, 0.0, 74.9), np.nan)
    im = ax.imshow(z_plot, origin="upper", interpolation="nearest", cmap=DBZH_COLORS, norm=DBZH_NORM, alpha=0.90)

    if contour_mask is not None and contour_mask.any():
        ax.contour(
            contour_mask.astype(float),
            levels=[0.5],
            colors=["#0f172a"],
            linewidths=0.72,
            linestyles="--",
        )

    if cax is not None:
        cax.cla()
        cb = fig.colorbar(im, cax=cax, ticks=[0, 5, 15, 25, 35, 40, 50, 60])
    else:
        cb = fig.colorbar(im, ax=ax, fraction=0.043, pad=0.02, ticks=[0, 5, 15, 25, 35, 40, 50, 60])
    cb.ax.tick_params(labelsize=7.5)
    cb.set_label("dBZ", fontsize=8, labelpad=2)
    ax.set_title(title, fontsize=10.6, fontweight="bold", color=title_color, pad=6)
    ax.set_xticks([]); ax.set_yticks([])
    return cb


def render_v2_case(
    row: pd.Series,
    reader: SeviriZarrClipReader,
    opera_root: Path,
    sub_map: dict,
    clutter_mask: np.ndarray,
    geom_4ch: np.ndarray,
    clip_out_dir: Path,
    *,
    ffmpeg_bin: str | None = None,
) -> dict:
    clip_out_dir.mkdir(parents=True, exist_ok=True)
    clip = reader.load(
        row["start_time"],
        origin_y=int(row["origin_y_native"]),
        origin_x=int(row["origin_x_native"]),
    )
    y0, x0 = int(row["y_nu0"]), int(row["x_wl0"])
    cs = clip.shape[-1]
    cos_z = float(np.nanmedian(geom_4ch[3, y0 : y0 + cs, x0 : x0 + cs]))
    px_area_km2 = 9.0 / max(cos_z, 0.25)

    times7 = pd.date_range(pd.Timestamp(row["start_time"]), periods=7, freq="15min")
    h5_paths = [_opera_h5_path(opera_root, t) for t in times7]

    dual = build_v2_dual_targets(h5_paths, sub_map, clutter_mask, qi_pos_min=0.05, valid_frac_min=0.5)

    lat_c = float(row["center_lat"])
    lon_c = float(row["center_lon"])
    lon_str = f"{abs(lon_c):.1f}°{'E' if lon_c >= 0 else 'W'}"

    tot_nuc50 = tot_A40 = tot_B40 = tot_R = tot_R40 = tot_only0 = 0
    tot_vA = tot_vB = 0
    tot_px = 7 * cs * cs

    for k, ts in enumerate(times7):
        # SEVIRI ends at t0 (frame 15); future frame k=6 uses SEVIRI at t0
        sev_idx = min(k * 3, 15)
        is_future = k == 6
        ir = clip[sev_idx, 4]
        wv = clip[sev_idx, 0]
        btd = wv - ir

        vA = dual["valid_A"][k]
        vB = dual["valid_B"][k]
        R = vB & (~vA)
        ld_k = dual["legacy_d"][k]

        zmaxA = dual["z_max_A"][k]
        zmaxB = dual["z_max_B"][k]
        zmeanA = dual["z_mean_A"][k]
        zmeanB = dual["z_mean_B"][k]
        pundA = dual["pure_und_A"][k]
        pundB = dual["pure_und_B"][k]

        n_ld = int(ld_k.sum())
        n_R = int(R.sum())
        n_A40 = int((vA & np.isfinite(zmaxA) & (zmaxA >= 40.0)).sum())
        n_B40 = int((vB & np.isfinite(zmaxB) & (zmaxB >= 40.0)).sum())
        n_R40 = int((R & np.isfinite(zmaxB) & (zmaxB >= 40.0)).sum())
        n_only0 = int((R & (dual["frac_qi_zero_B"][k] >= 0.999)).sum())

        tot_nuc50 += n_ld
        tot_A40 += n_A40
        tot_B40 += n_B40
        tot_R += n_R
        tot_R40 += n_R40
        tot_only0 += n_only0
        tot_vA += int(vA.sum())
        tot_vB += int(vB.sum())

        fig, axes = plt.subplots(1, 4, figsize=(17.6, 4.75), facecolor="#ffffff")

        # (b) Nucleo 50 (legacy 50/40 mask)
        ax1 = axes[1]
        ax1.imshow(ir, origin="upper", interpolation="nearest", cmap="gray_r", vmin=205, vmax=285, alpha=0.82)
        ld_rgba = np.zeros((cs, cs, 4), dtype=np.float32)
        ld_rgba[ld_k] = (0.02, 0.59, 0.41, 0.92)
        ax1.imshow(ld_rgba, origin="upper", interpolation="nearest")
        if ld_k.any():
            ax1.contour(ld_k.astype(float), levels=[0.5], colors=["#064e3b"], linewidths=0.7)
        ax1.set_title(f"(b) Nucleo 50 ({n_ld} px)", fontsize=10.6, fontweight="bold", color="#991b1b", pad=6)
        ax1.set_xticks([]); ax1.set_yticks([])

        # (c) Continuo A (z_max)
        cb2 = _draw_continuous_panel(
            axes[2], ir, zmaxA, vA, pundA,
            is_mean=False,
            title="(c) Continuo A (QI > 0.05)",
            title_color="#0369a1",
            fig=fig,
        )
        # (d) Continuo B (z_max, with dashed R contour)
        cb3 = _draw_continuous_panel(
            axes[3], ir, zmaxB, vB, pundB,
            is_mean=False,
            title="(d) Continuo B (+ QI = 0)",
            title_color="#0f172a",
            contour_mask=R,
            fig=fig,
        )

        # (a) IR 10.8 um (initial)
        ax0 = axes[0]
        im0_ir = ax0.imshow(ir, origin="upper", interpolation="nearest", cmap="gray_r", vmin=205, vmax=285)
        cb0 = fig.colorbar(im0_ir, ax=ax0, fraction=0.043, pad=0.02, ticks=[210, 230, 250, 270])
        cb0.ax.tick_params(labelsize=7.5)
        cb0.set_label("K", fontsize=8, labelpad=2)
        _add_scalebar(ax0, cos_z, cs=cs)
        t_suffix = " (t₀)" if is_future else ""
        ax0.set_title(f"(a) IR 10.8 µm{t_suffix}", fontsize=10.6, fontweight="bold", color="#0f172a", pad=6)
        ax0.set_xticks([]); ax0.set_yticks([])

        hdr_extra = "  ·  TARGET FUTURO (t₀ + 15 min)" if is_future else ""
        fig.suptitle(
            f"{ts:%Y-%m-%d %H:%M} UTC  ·  {lat_c:.1f}°N, {lon_str}{hdr_extra}",
            fontsize=11.3,
            fontweight="bold",
            color="#b45309" if is_future else "#1e293b",
            y=0.975,
        )
        handles = [
            Patch(fc="#059669", ec="#064e3b", label="Nucleo 50 (QI > 0.5, 50/40 dBZ)"),
            Patch(fc=(0.39, 0.45, 0.55, 0.45), ec="#475569", lw=0.6, label="Non osservato / escluso QC (distinto da undetect)"),
            Line2D([0], [0], color="#0f172a", lw=1.1, ls="--", label="Contorno zone recuperate R = B \\ A (QI = 0 numerico)"),
        ]
        fig.legend(
            handles=handles, loc="lower center", ncol=3, frameon=False,
            fontsize=8.3, bbox_to_anchor=(0.5, 0.008),
        )
        plt.tight_layout(rect=[0.0, 0.06, 1.0, 0.93])

        # Save 1: IR + z_max
        p_ir_max = clip_out_dir / f"f{k}_ir_zmax.png"
        fig.savefig(p_ir_max, dpi=170, facecolor="#ffffff")

        # Compute exact pixel x-cut between panel (a) (+ colorbar) and panel (b) for zero-jitter PIL merge
        fig.canvas.draw()
        w_px = int(round(fig.get_figwidth() * 170))
        x_cut = int(round(axes[1].get_position().x0 * w_px)) - 4

        # Save 2: BTD + z_max (reuse cax0)
        cax0 = cb0.ax
        cax0.cla()
        ax0.cla()
        im0_btd = ax0.imshow(btd, origin="upper", interpolation="nearest", cmap=BTD_CMAP, vmin=-25.0, vmax=3.0)
        cb0_btd = fig.colorbar(im0_btd, cax=cax0, ticks=[-25, -15, -8, -3, 0, 3])
        cb0_btd.ax.tick_params(labelsize=7.5)
        cb0_btd.set_label("K", fontsize=8, labelpad=2)
        _add_scalebar(ax0, cos_z, cs=cs)
        ax0.set_title(f"(a) WV 6.2 − IR 10.8{t_suffix}", fontsize=10.6, fontweight="bold", color="#0f172a", pad=6)
        ax0.set_xticks([]); ax0.set_yticks([])
        p_btd_max = clip_out_dir / f"f{k}_btd_zmax.png"
        fig.savefig(p_btd_max, dpi=170, facecolor="#ffffff")

        # Save 3: BTD + z_mean (reuse cax2, cax3)
        cax2, cax3 = cb2.ax, cb3.ax
        axes[2].cla()
        axes[3].cla()
        _draw_continuous_panel(
            axes[2], ir, zmeanA, vA, pundA,
            is_mean=True,
            title="(c) Continuo A · z_mean (QI > 0.05)",
            title_color="#0369a1",
            cax=cax2,
            fig=fig,
        )
        _draw_continuous_panel(
            axes[3], ir, zmeanB, vB, pundB,
            is_mean=True,
            title="(d) Continuo B · z_mean (+ QI = 0)",
            title_color="#0f172a",
            contour_mask=R,
            cax=cax3,
            fig=fig,
        )
        p_btd_mean = clip_out_dir / f"f{k}_btd_zmean.png"
        fig.savefig(p_btd_mean, dpi=170, facecolor="#ffffff")
        plt.close(fig)

        # Save 4: IR + z_mean via exact pixel-locked composite (left panel from ir_zmax + right 3 from btd_zmean)
        with Image.open(p_ir_max) as im_left, Image.open(p_btd_mean) as im_right:
            merged = im_right.copy()
            merged.paste(im_left.crop((0, 0, x_cut, im_left.height)), (0, 0))
            merged.save(clip_out_dir / f"f{k}_ir_zmean.png", compress_level=3)

    if ffmpeg_bin is not None:
        for rad in ("btd", "ir"):
            for stat in ("zmax", "zmean"):
                subprocess.run(
                    [
                        ffmpeg_bin, "-y", "-loglevel", "error", "-framerate", "2",
                        "-i", str(clip_out_dir / f"f%d_{rad}_{stat}.png"),
                        "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2",
                        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
                        str(clip_out_dir / f"video_{rad}_{stat}.mp4"),
                    ],
                    check=False,
                )

    area_A40 = float((tot_A40 / 7.0) * px_area_km2)
    area_B40 = float((tot_B40 / 7.0) * px_area_km2)
    area_nuc50 = float((tot_nuc50 / 7.0) * px_area_km2)
    cov_A = 100.0 * tot_vA / tot_px
    cov_B = 100.0 * tot_vB / tot_px

    cat_map = {"convective": "CONV", "stratiform": "STRAT", "clutter_control": "QC/CTRL"}
    return {
        "clip_id": str(row["clip_id"]),
        "category": str(row["category"]),
        "cat_short": cat_map.get(str(row["category"]), "CASE"),
        "split": str(row["split"]),
        "label": f"{str(row['start_time'])[:16]} UTC · {lat_c:.1f}°N {lon_str}",
        "title": f"{row['clip_id']} ({lat_c:.1f}°N, {lon_str})",
        "meta": (
            f"Copertura: A {cov_A:.1f}% → B {cov_B:.1f}% (+{tot_R:,} px R)  |  "
            f"Z≥40: Nucleo 50 {tot_nuc50:,} px · A {tot_A40:,} px · B {tot_B40:,} px (+{tot_R40:,} in R)"
        ),
        "cov_A_pct": round(cov_A, 1),
        "cov_B_pct": round(cov_B, 1),
        "area_A40_km2": round(area_A40, 1),
        "area_B40_km2": round(area_B40, 1),
        "area_nuc50_km2": round(area_nuc50, 1),
        "nuc50_px": tot_nuc50,
        "A40_px": tot_A40,
        "B40_px": tot_B40,
        "R_px": tot_R,
        "R40_px": tot_R40,
        "only0_px": tot_only0,
        "vA_px": tot_vA,
        "vB_px": tot_vB,
        "dir": f"cases/{row['clip_id']}",
    }


def render_v2_summary_chart(cases_meta: list[dict], out_png: Path) -> None:
    """Two-panel publication summary: (left) >=40 dBZ area Nucleo 50 vs A vs B; (right) coverage A vs B."""
    conv = [c for c in cases_meta if c["A40_px"] >= 500]
    labels = [f"{c['label'][:10]} ({c['title'].split('(')[-1].rstrip(')')})" for c in conv]
    y = np.arange(len(conv))
    nuc_a = np.array([c["area_nuc50_km2"] for c in conv])
    a_a = np.array([c["area_A40_km2"] for c in conv])
    b_a = np.array([c["area_B40_km2"] for c in conv])
    cov_a = np.array([c["cov_A_pct"] for c in conv])
    cov_b = np.array([c["cov_B_pct"] for c in conv])

    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(14.5, 6.6), facecolor="#ffffff", gridspec_kw={"width_ratios": [1.35, 1.0]})
    h = 0.26
    ax0.barh(y - h, b_a, height=h, color="#0f172a", alpha=0.85, label="Continuo B (A ∪ QI=0)")
    ax0.barh(y, a_a, height=h, color="#0284c7", alpha=0.92, label="Continuo A (QI > 0.05)")
    ax0.barh(y + h, nuc_a, height=h, color="#059669", alpha=0.92, label="Nucleo 50 (QI > 0.5, 50/40)")
    ax0.set_yticks(y)
    ax0.set_yticklabels(labels, fontsize=8.4)
    ax0.invert_yaxis()
    ax0.set_xlabel("Area media per frame ≥40 dBZ (km²)", fontsize=9.8, fontweight="bold")
    ax0.set_title("(a) Superficie convettiva ≥40 dBZ (7 frame)", fontsize=10.8, fontweight="bold", pad=8)
    ax0.grid(axis="x", linestyle=":", alpha=0.45)
    ax0.spines["top"].set_visible(False); ax0.spines["right"].set_visible(False)
    ax0.legend(loc="lower right", frameon=True, facecolor="#ffffff", edgecolor="#cbd5e1", fontsize=8.4)

    h2 = 0.34
    ax1.barh(y - h2 / 2, cov_b, height=h2, color="#0f172a", alpha=0.82, label="Copertura valida B (+ QI=0)")
    ax1.barh(y + h2 / 2, cov_a, height=h2, color="#0284c7", alpha=0.90, label="Copertura valida A (QI > 0.05)")
    for yi, ca, cb in zip(y, cov_a, cov_b):
        if cb - ca >= 0.8:
            ax1.text(cb + 0.8, yi, f"+{cb - ca:.1f}%", va="center", ha="left", fontsize=7.8, color="#0f172a", fontweight="bold")
    ax1.set_yticks(y)
    ax1.set_yticklabels([])
    ax1.invert_yaxis()
    ax1.set_xlim(0, 108)
    ax1.set_xlabel("Copertura valida del crop (%)", fontsize=9.8, fontweight="bold")
    ax1.set_title("(b) Guadagno di continuità spaziale B vs A", fontsize=10.8, fontweight="bold", pad=8)
    ax1.grid(axis="x", linestyle=":", alpha=0.45)
    ax1.spines["top"].set_visible(False); ax1.spines["right"].set_visible(False)
    ax1.legend(loc="lower left", frameon=True, facecolor="#ffffff", edgecolor="#cbd5e1", fontsize=8.4)

    plt.tight_layout()
    fig.savefig(out_png, dpi=170, facecolor="#ffffff")
    plt.close(fig)


def write_v2_html(out_dir: Path, cases_meta: list[dict]) -> Path:
    tot_nuc = sum(c["nuc50_px"] for c in cases_meta)
    tot_A40 = sum(c["A40_px"] for c in cases_meta)
    tot_B40 = sum(c["B40_px"] for c in cases_meta)
    tot_R = sum(c["R_px"] for c in cases_meta)
    tot_R40 = sum(c["R40_px"] for c in cases_meta)
    tot_only0 = sum(c["only0_px"] for c in cases_meta)
    nuc_share = 100.0 * tot_nuc / max(tot_A40, 1)
    r40_share = 100.0 * tot_R40 / max(tot_R, 1)
    only0_share = 100.0 * tot_only0 / max(tot_R, 1)

    html = f"""<!doctype html>
<html lang="it">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>OPERA–SEVIRI v2 · Galleria Confronto (Nucleo 50 · Continuo A · Continuo B da 0 dBZ)</title>
<style>
  :root {{ --bg:#f8fafc; --card:#fff; --ink:#0f172a; --muted:#475569; --acc:#0284c7; --line:#e2e8f0; }}
  * {{ box-sizing:border-box; }}
  body {{ margin:0; font:15px/1.5 system-ui,-apple-system,sans-serif; background:var(--bg); color:var(--ink); }}
  header {{ background:#0f172a; color:#f8fafc; padding:18px 28px; }}
  header h1 {{ margin:0 0 4px; font-size:21px; }}
  header p {{ margin:0; color:#cbd5e1; font-size:13.5px; }}
  main {{ max-width:1700px; margin:0 auto; padding:20px 24px 60px; }}
  .panel {{ background:var(--card); border:1px solid var(--line); border-radius:10px; padding:16px 20px; margin-bottom:18px; }}
  .kpis {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(225px,1fr)); gap:12px; margin-bottom:16px; }}
  .kpi {{ background:var(--card); border:1px solid var(--line); border-radius:10px; padding:12px 14px; }}
  .kpi .v {{ font-size:20px; font-weight:700; color:var(--acc); }}
  .kpi .l {{ font-size:12px; color:var(--muted); }}
  #viewer {{ position:sticky; top:0; z-index:20; background:#fff; border:2px solid var(--acc); border-radius:10px; padding:14px; margin-bottom:18px; box-shadow:0 6px 18px rgba(15,23,42,.08); }}
  #viewer img {{ width:100%; border-radius:4px; background:#fff; display:block; }}
  .controls {{ display:flex; flex-wrap:wrap; align-items:center; gap:9px; margin-top:10px; }}
  button, a.btn, select {{ border:1px solid #cbd5e1; background:#f8fafc; color:#0f172a; padding:6px 10px; border-radius:6px; cursor:pointer; font:inherit; font-size:13px; text-decoration:none; }}
  select {{ background:#fff; font-weight:600; border-color:#0284c7; }}
  button.primary, button.active {{ background:var(--acc); color:#fff; border-color:var(--acc); }}
  .filters {{ display:flex; flex-wrap:wrap; gap:8px; margin-bottom:12px; }}
  .grid {{ display:grid; grid-template-columns:repeat(auto-fill,minmax(370px,1fr)); gap:12px; }}
  .card {{ background:#fff; border:1px solid var(--line); border-radius:8px; overflow:hidden; cursor:pointer; transition:.12s; }}
  .card:hover {{ border-color:var(--acc); transform:translateY(-1px); }}
  .card.selected {{ border:2px solid var(--acc); }}
  .card img {{ width:100%; display:block; }}
  .card .meta {{ padding:8px 10px; font-size:12px; color:#334155; }}
  .badge {{ display:inline-block; padding:1px 6px; border-radius:4px; font-size:11px; font-weight:600; color:#fff; margin-right:5px; }}
  .b-convective {{ background:#0284c7; }}
  .b-stratiform {{ background:#d97706; }}
  .b-clutter_control {{ background:#64748b; }}
  .summary-img {{ width:100%; max-width:1280px; display:block; margin:0 auto; }}
</style>
</head>
<body>
<header>
  <h1>OPERA–SEVIRI v2 · Galleria Confronto (Nucleo 50 · Continuo A · Continuo B da 0 dBZ)</h1>
  <p>(a) SEVIRI selezionabile (WV 6.2 − IR 10.8 / IR 10.8 µm) · (b) Nucleo 50 (QI &gt; 0.5, 50/40) · (c) Continuo A (QI &gt; 0.05, da 0 dBZ) · (d) Continuo B (+ QI=0 numerico, da 0 dBZ, contorno tratteggiato su R = B \\ A) · 7 frame [t₀−75m .. t₀+15m]</p>
</header>
<main>
  <div class="kpis">
    <div class="kpi"><div class="v">{tot_nuc:,} px ({nuc_share:.1f}% di A)</div><div class="l">Nucleo 50 residuo sui 20 casi × 7 frame (frammentato, inadatto)</div></div>
    <div class="kpi"><div class="v">{tot_A40:,} px</div><div class="l">Nuclei ≥40 dBZ sul Supporto A (QI &gt; 0.05, post-clutter &amp; anti-stuck)</div></div>
    <div class="kpi"><div class="v">{tot_B40:,} px (+{tot_B40 - tot_A40:,})</div><div class="l">Nuclei ≥40 dBZ sul Supporto B (A ∪ QI=0 numerico)</div></div>
    <div class="kpi"><div class="v">+{tot_R:,} px in R</div><div class="l">Impronte recuperate da QI=0 ({r40_share:.1f}% ≥40 dBZ · {only0_share:.1f}% solo QI=0)</div></div>
  </div>

  <div id="viewer">
    <div id="v-title" style="font-weight:700;margin-bottom:8px;">Seleziona un caso</div>
    <img id="v-img" src="" alt="Confronto v2 a 4 pannelli">
    <div class="controls">
      <label for="rad-select" style="font-size:13px;font-weight:600;color:#334155;">(a) SEVIRI:</label>
      <select id="rad-select">
        <option value="btd">WV 6.2 − IR 10.8 (BTD)</option>
        <option value="ir">IR 10.8 µm</option>
      </select>
      <label for="stat-select" style="font-size:13px;font-weight:600;color:#334155;">(c–d) Statistica:</label>
      <select id="stat-select">
        <option value="zmax">z_max (picco 3×3)</option>
        <option value="zmean">z_mean (media impronta)</option>
      </select>
      <button id="play-btn" class="primary">Play</button>
      <button id="prev-f">← Frame</button>
      <input id="f-slider" type="range" min="0" max="6" value="2" style="width:180px">
      <button id="next-f">Frame →</button>
      <span id="f-lbl" style="font-size:13px;color:#334155;font-weight:600;"></span>
      <a id="mp4-link" class="btn" href="#" target="_blank">Apri video MP4</a>
      <span id="v-meta" style="margin-left:auto;font-size:12px;color:#475569;"></span>
    </div>
  </div>

  <div class="panel">
    <h2 style="margin:0 0 10px;font-size:16px;">{len(cases_meta)} casi curati · 7 frame per clip (ordinati per area ≥40 dBZ su A)</h2>
    <div class="filters">
      <button data-f="all" class="active">Tutti ({len(cases_meta)})</button>
      <button data-f="convective">Sistemi convettivi</button>
      <button data-f="stratiform">Stratiforme</button>
      <button data-f="clutter_control">Clutter alpino / Hard negative</button>
    </div>
    <div id="grid" class="grid"></div>
  </div>

  <div class="panel">
    <h2 style="margin:0 0 10px;font-size:16px;">Sintesi quantitativa v2: superficie convettiva e guadagno di continuità B vs A</h2>
    <img class="summary-img" src="v2_gallery_summary.png" alt="Sintesi quantitativa v2">
  </div>
</main>
<script>
const CASES = {json.dumps(cases_meta, ensure_ascii=False)};
const STEP_LBL = ['t₀−75m','t₀−60m','t₀−45m','t₀−30m','t₀−15m','t₀','t₀+15m (futuro)'];
let cur = 0, fr = 2, rad = 'btd', stat = 'zmax', filter = 'all', timer = null;
const vImg = document.getElementById('v-img');
const vTitle = document.getElementById('v-title');
const vMeta = document.getElementById('v-meta');
const radSel = document.getElementById('rad-select');
const statSel = document.getElementById('stat-select');
const fSlider = document.getElementById('f-slider');
const fLbl = document.getElementById('f-lbl');
const playBtn = document.getElementById('play-btn');
const mp4Link = document.getElementById('mp4-link');

function show() {{
  const c = CASES[cur];
  if (!c) return;
  fr = Math.max(0, Math.min(6, fr));
  vImg.src = c.dir + '/f' + fr + '_' + rad + '_' + stat + '.png';
  mp4Link.href = c.dir + '/video_' + rad + '_' + stat + '.mp4';
  vTitle.textContent = c.title;
  vMeta.textContent = c.meta;
  fSlider.value = fr;
  fLbl.textContent = 'Frame ' + (fr+1) + '/7 (' + STEP_LBL[fr] + ')';
  document.querySelectorAll('.card').forEach(el => el.classList.toggle('selected', Number(el.dataset.idx) === cur));
}}
function renderGrid() {{
  const g = document.getElementById('grid');
  g.innerHTML = '';
  CASES.forEach((c, idx) => {{
    if (filter !== 'all' && c.category !== filter) return;
    const d = document.createElement('div');
    d.className = 'card' + (idx === cur ? ' selected' : '');
    d.dataset.idx = idx;
    d.innerHTML = `<img loading="lazy" src="${{c.dir}}/f2_${{rad}}_${{stat}}.png" alt="${{c.clip_id}}">
      <div class="meta"><span class="badge b-${{c.category}}">${{c.cat_short}}</span><b>${{c.label}}</b><br>${{c.meta}}</div>`;
    d.onclick = () => {{ cur = idx; show(); window.scrollTo({{top:0,behavior:'smooth'}}); }};
    g.appendChild(d);
  }});
}}
radSel.onchange = () => {{ rad = radSel.value; show(); renderGrid(); }};
statSel.onchange = () => {{ stat = statSel.value; show(); renderGrid(); }};
playBtn.onclick = () => {{
  if (timer) {{ clearInterval(timer); timer = null; playBtn.textContent = 'Play'; }}
  else {{ playBtn.textContent = 'Pausa'; timer = setInterval(() => {{ fr = (fr+1) % 7; show(); }}, 700); }}
}};
fSlider.oninput = () => {{ fr = Number(fSlider.value); show(); }};
document.getElementById('prev-f').onclick = () => {{ fr = (fr + 6) % 7; show(); }};
document.getElementById('next-f').onclick = () => {{ fr = (fr + 1) % 7; show(); }};
document.querySelectorAll('.filters button').forEach(b => b.onclick = () => {{
  filter = b.dataset.f;
  document.querySelectorAll('.filters button').forEach(x => x.classList.toggle('active', x === b));
  renderGrid();
}});
document.addEventListener('keydown', e => {{
  if (e.key === 'ArrowRight') {{ fr = (fr + 1) % 7; show(); }}
  else if (e.key === 'ArrowLeft') {{ fr = (fr + 6) % 7; show(); }}
}});
renderGrid(); show();
</script>
</body>
</html>"""
    idx = out_dir / "index.html"
    idx.write_text(html, encoding="utf-8")
    return idx


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-dir", type=Path, default=DEFAULT_DATASET_DIR)
    parser.add_argument("--seviri-root", type=Path, default=DEFAULT_SEVIRI_ROOT)
    parser.add_argument("--out-dir", type=Path, default=None)
    args = parser.parse_args()

    ds_dir = args.dataset_dir
    out_dir = args.out_dir or (ds_dir / "gallery_v2")
    out_dir.mkdir(parents=True, exist_ok=True)

    proto = json.loads((ds_dir / "protocol.json").read_text(encoding="utf-8"))
    opera_root = Path(proto["opera_root"])
    clutter_mask = np.load(ds_dir / "clutter_map_train_only.npz")["clutter_mask"]
    geom = np.load(ds_dir / "view_geometry.npz")
    x_wl, y_nu, geom_4ch = geom["x_wl"], geom["y_nu"], geom["geom_4ch"]

    cases_df = select_v2_cases(ds_dir, opera_root)
    print(f"[V2Gallery] Rendering {len(cases_df)} cases × 7 frames × 4 views (IR/BTD × zmax/zmean)...")

    ffmpeg_bin = shutil.which("ffmpeg")
    if ffmpeg_bin is None:
        cand = Path(r"C:\ffmpeg\bin\ffmpeg.EXE")
        if cand.exists():
            ffmpeg_bin = str(cand)

    reader = SeviriZarrClipReader(args.seviri_root, num_frames=16, cadence_minutes=5, crop_size=224)
    wkt_cache: dict[str, str] = {}
    cases_meta: list[dict] = []

    try:
        for idx, row in cases_df.iterrows():
            day = str(row["start_time"])[:10].replace("-", "")
            if day not in wkt_cache:
                zp = args.seviri_root / day[:4] / f"{day}.zarr"
                with xr.open_zarr(zp, consolidated=True) as z:
                    wkt_cache[day] = str(z.attrs["projection_wkt"])
            x0, y0 = int(row["x_wl0"]), int(row["y_nu0"])
            sub_map = precompute_crop_opera_subgrid(
                x_wl[x0 : x0 + 224], y_nu[y0 : y0 + 224], wkt_cache[day], subgrid=3, halo_px=20
            )
            meta = render_v2_case(
                row,
                reader,
                opera_root,
                sub_map,
                clutter_mask,
                geom_4ch,
                out_dir / "cases" / str(row["clip_id"]),
                ffmpeg_bin=ffmpeg_bin,
            )
            cases_meta.append(meta)
            if (idx + 1) % 4 == 0 or idx + 1 == len(cases_df):
                print(
                    f"  [V2Gallery] {idx + 1}/{len(cases_df)} rendered "
                    f"({row['clip_id']} · A:{meta['cov_A_pct']:.1f}%→B:{meta['cov_B_pct']:.1f}% · R={meta['R_px']})"
                )
    finally:
        reader.close()

    cases_meta.sort(key=lambda c: (-c["area_A40_km2"], -c["B40_px"]))
    render_v2_summary_chart(cases_meta, out_dir / "v2_gallery_summary.png")
    idx_path = write_v2_html(out_dir, cases_meta)
    print(f"[DONE] V2 gallery written to {idx_path} ({len(cases_meta)} cases)")


if __name__ == "__main__":
    main()
