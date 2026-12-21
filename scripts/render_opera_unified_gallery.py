"""Render a single unified publication-grade OPERA-SEVIRI comparison gallery.

Layout (4 clean publication panels, white background, 180 DPI):
  (a) SEVIRI radiometric panel — selectable via HTML dropdown between:
        - IR 10.8 um (205-285 K)
        - WV 6.2 - IR 10.8 (-25 to +3 K)
  (b) OPERA DBZH integrale — raw continuous reflectivity on SEVIRI grid (no QI cut, no clutter filter)
  (c) OPERA DBZH improved — continuous reflectivity with minimal QC (QI > 0.05, post-clutter, anti-stuck)
  (d) Nucleo 50 — legacy binary hysteresis mask (QI > 0.5, >=50 dBZ seed + >=40 dBZ halo, 4 km closing + Gaussian)

Outputs standalone publication PNG pairs (f{i}_ir.png, f{i}_btd.png), matching H.264 MP4s
(video_ir.mp4, video_btd.mp4), a quantitative summary figure comparing all 4 radar target
strategies (Integrale, Improved QI>0.05, Base QI>0.20, Nucleo 50), and
``gallery_unified/index.html``.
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
import numpy as np
import pandas as pd
import xarray as xr

from emma_gpm.opera_dataset import (
    build_clip_opera_targets,
    precompute_crop_opera_subgrid,
    read_opera_h5,
)
from emma_gpm.seviri_clips import SeviriZarrClipReader


DEFAULT_DATASET_DIR = Path(
    r"E:\Datasets\Deep_convection\processed\opera_seviri_dataset_v1_20261220"
)
DEFAULT_SEVIRI_ROOT = Path(r"E:\Datasets\MSG-SEVIRI")

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "axes.edgecolor": "#1e293b",
        "axes.linewidth": 0.75,
    }
)

DBZH_COLORS = ListedColormap(
    [
        "#64d2ff", "#00a6fb", "#00d26a", "#22b14c", "#b5e61d",
        "#fff200", "#ff9f1c", "#ff5400", "#d90429", "#b5179e", "#e0aaff",
    ]
)
DBZH_BOUNDS = [0, 5, 10, 15, 20, 25, 30, 35, 40, 50, 60, 75]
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


def select_unified_cases(dataset_dir: Path, opera_root: Path) -> pd.DataFrame:
    """Select 20 curated cases spanning storms, Alpine clutter, stratiform, and hard negatives."""
    diag = pd.read_csv(dataset_dir / "manifests" / "diagnostic_before_after.csv")
    # 8 convective green100 events + #003 (Alpine clutter/orography diagnostic)
    diag_pick = diag[diag["green100_idx"].isin([1, 2, 3, 4, 14, 15, 33, 37, 52])].copy()
    diag_pick["category"] = np.where(
        diag_pick["green100_idx"] == 3, "clutter_control", "convective"
    )

    dfs = []
    for sp in ("test", "validation", "train"):
        df = pd.read_csv(dataset_dir / "manifests" / f"{sp}.csv")
        dfs.append(df)
    pool = pd.concat(dfs, ignore_index=True)
    pool["year"] = pd.to_datetime(pool["start_time"]).dt.year
    pool["day"] = pool["start_time"].astype(str).str[:10]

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

    # Add 2 stratiform_moderate + 1 cold hard_negative control from Val/Test
    vt = pool[pool["split"].isin(["test", "validation"])]
    _take(vt[vt["regime"] == "stratiform_moderate"], 2, "stratiform", sort_col="pos40_px")
    _take(vt[vt["regime"] == "hard_negative"], 1, "clutter_control", sort_col="cold_frac")

    extra_df = pd.DataFrame(picked_extra)

    cols = [
        "clip_id", "split", "start_time", "end_time", "y_nu0", "x_wl0",
        "origin_y_native", "origin_x_native", "center_lat", "center_lon", "category",
    ]
    out = pd.concat([diag_pick[cols], extra_df[cols]], ignore_index=True)

    def _ok(start_iso: str) -> bool:
        seq = pd.date_range(pd.Timestamp(start_iso), periods=6, freq="15min")
        return all(_opera_h5_path(opera_root, t).is_file() for t in seq)

    return out[out["start_time"].map(_ok)].reset_index(drop=True)


def _compute_raw_zmax_on_seviri(h5_paths: list[Path], sub_map: dict) -> np.ndarray:
    """Project raw OPERA DBZH onto SEVIRI 224x224 grid (no QI cut, no clutter, no anti-stuck)."""
    bounds = sub_map["bounds"]
    inb = sub_map["inside"]
    iy = sub_map["rr_rel"]
    ix = sub_map["cc_rel"]
    out = np.full((len(h5_paths), *sub_map["crop_shape"]), np.nan, dtype=np.float32)
    for k, p in enumerate(h5_paths):
        fr = read_opera_h5(p, bounds=bounds)
        det = inb & fr.is_detected[iy, ix]
        dbz = np.where(det, fr.dbzh[iy, ix], np.nan)
        with np.errstate(all="ignore"):
            out[k] = np.nanmax(dbz, axis=(-2, -1)).astype(np.float32)
    return out


def render_unified_case(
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

    times6 = pd.date_range(pd.Timestamp(row["start_time"]), periods=6, freq="15min")
    h5_paths = [_opera_h5_path(opera_root, t) for t in times6]

    # Preload full cropped frames once to avoid re-reading H5 files 3 times
    raw_zmax = _compute_raw_zmax_on_seviri(h5_paths, sub_map)
    t_imp = build_clip_opera_targets(
        h5_paths,
        sub_map,
        clutter_mask_full=clutter_mask,
        qi_min=0.05,
        valid_frac_min=0.5,
        include_legacy_mask_d=True,
    )
    t_v1 = build_clip_opera_targets(
        h5_paths,
        sub_map,
        clutter_mask_full=clutter_mask,
        qi_min=0.20,
        valid_frac_min=0.5,
    )

    valid_imp = t_imp["valid_mask"]
    z_imp = t_imp["z_max_dbz"].astype(np.float32)
    leg_d = t_imp["legacy_mask_d"].astype(bool)

    valid_v1 = t_v1["valid_mask"]
    z_v1 = t_v1["z_max_dbz"].astype(np.float32)

    lat_c = float(row["center_lat"])
    lon_c = float(row["center_lon"])
    lon_str = f"{abs(lon_c):.1f}°{'E' if lon_c >= 0 else 'W'}"

    tot_raw40 = tot_imp40 = tot_v140 = tot_nuc50 = 0
    tot_raw_gt5 = tot_imp_gt5 = 0

    for i, ts in enumerate(times6):
        ir = clip[i * 3, 4]
        wv = clip[i * 3, 0]
        btd = wv - ir

        zr_i = raw_zmax[i]
        zr_plot = np.where(np.isfinite(zr_i) & (zr_i >= 5.0), np.clip(zr_i, 0.0, 74.9), np.nan)

        vi = valid_imp[i] & np.isfinite(z_imp[i])
        zi_plot = np.where(vi & (z_imp[i] >= 5.0), np.clip(z_imp[i], 0.0, 74.9), np.nan)

        ld_i = leg_d[i]
        vv1 = valid_v1[i] & np.isfinite(z_v1[i])

        n_raw40 = int(np.sum(np.isfinite(zr_i) & (zr_i >= 40.0)))
        n_imp40 = int(np.sum(vi & (z_imp[i] >= 40.0)))
        n_v140 = int(np.sum(vv1 & (z_v1[i] >= 40.0)))
        n_ld = int(ld_i.sum())

        tot_raw40 += n_raw40
        tot_imp40 += n_imp40
        tot_v140 += n_v140
        tot_nuc50 += n_ld
        tot_raw_gt5 += int(np.sum(np.isfinite(zr_i) & (zr_i >= 5.0)))
        tot_imp_gt5 += int(np.sum(vi & (z_imp[i] >= 5.0)))

        # Build figure once; save IR version, then swap only panel (a) to save BTD version
        fig, axes = plt.subplots(1, 4, figsize=(17.6, 4.55), facecolor="#ffffff")

        # (b) OPERA DBZH integrale (raw continuous)
        ax1 = axes[1]
        ax1.imshow(ir, origin="upper", interpolation="nearest", cmap="gray_r", vmin=205, vmax=285, alpha=0.52)
        im1 = ax1.imshow(zr_plot, origin="upper", interpolation="nearest", cmap=DBZH_COLORS, norm=DBZH_NORM, alpha=0.90)
        cb1 = fig.colorbar(im1, ax=ax1, fraction=0.043, pad=0.02, ticks=[5, 15, 25, 35, 40, 50, 60])
        cb1.ax.tick_params(labelsize=7.5)
        cb1.set_label("dBZ", fontsize=8, labelpad=2)
        ax1.set_title("(b) OPERA DBZH integrale", fontsize=10.8, fontweight="bold", color="#0f172a", pad=6)
        ax1.set_xticks([]); ax1.set_yticks([])

        # (c) OPERA DBZH improved (QI > 0.05, post-clutter, anti-stuck)
        ax2 = axes[2]
        ax2.imshow(ir, origin="upper", interpolation="nearest", cmap="gray_r", vmin=205, vmax=285, alpha=0.52)
        im2 = ax2.imshow(zi_plot, origin="upper", interpolation="nearest", cmap=DBZH_COLORS, norm=DBZH_NORM, alpha=0.90)
        cb2 = fig.colorbar(im2, ax=ax2, fraction=0.043, pad=0.02, ticks=[5, 15, 25, 35, 40, 50, 60])
        cb2.ax.tick_params(labelsize=7.5)
        cb2.set_label("dBZ", fontsize=8, labelpad=2)
        ax2.set_title("(c) OPERA DBZH improved", fontsize=10.8, fontweight="bold", color="#0369a1", pad=6)
        ax2.set_xticks([]); ax2.set_yticks([])

        # (d) Nucleo 50 (legacy 50/40 hysteresis mask, QI > 0.5)
        ax3 = axes[3]
        ax3.imshow(ir, origin="upper", interpolation="nearest", cmap="gray_r", vmin=205, vmax=285, alpha=0.82)
        ld_rgba = np.zeros((cs, cs, 4), dtype=np.float32)
        ld_rgba[ld_i] = (0.02, 0.59, 0.41, 0.92)
        ax3.imshow(ld_rgba, origin="upper", interpolation="nearest")
        if ld_i.any():
            ax3.contour(ld_i.astype(float), levels=[0.5], colors=["#064e3b"], linewidths=0.7)
        ax3.set_title(f"(d) Nucleo 50 ({n_ld} px)", fontsize=10.8, fontweight="bold", color="#991b1b", pad=6)
        ax3.set_xticks([]); ax3.set_yticks([])

        fig.suptitle(
            f"{ts:%Y-%m-%d %H:%M} UTC  ·  {lat_c:.1f}°N, {lon_str}",
            fontsize=11.5,
            fontweight="bold",
            color="#1e293b",
            y=0.975,
        )

        # --- Version 1: (a) IR 10.8 um ---
        ax0 = axes[0]
        im0_ir = ax0.imshow(ir, origin="upper", interpolation="nearest", cmap="gray_r", vmin=205, vmax=285)
        cb0 = fig.colorbar(im0_ir, ax=ax0, fraction=0.043, pad=0.02, ticks=[210, 230, 250, 270])
        cb0.ax.tick_params(labelsize=7.5)
        cb0.set_label("K", fontsize=8, labelpad=2)
        _add_scalebar(ax0, cos_z, cs=cs)
        ax0.set_title("(a) IR 10.8 µm", fontsize=10.8, fontweight="bold", color="#0f172a", pad=6)
        ax0.set_xticks([]); ax0.set_yticks([])
        plt.tight_layout(rect=[0.0, 0.01, 1.0, 0.93])
        fig.savefig(clip_out_dir / f"f{i}_ir.png", dpi=180, facecolor="#ffffff")

        # --- Version 2: (a) WV 6.2 - IR 10.8 (reuse exact cax for zero layout shift on toggle) ---
        cax0 = cb0.ax
        cax0.cla()
        ax0.cla()
        im0_btd = ax0.imshow(btd, origin="upper", interpolation="nearest", cmap=BTD_CMAP, vmin=-25.0, vmax=3.0)
        cb0_btd = fig.colorbar(im0_btd, cax=cax0, ticks=[-25, -15, -8, -3, 0, 3])
        cb0_btd.ax.tick_params(labelsize=7.5)
        cb0_btd.set_label("K", fontsize=8, labelpad=2)
        _add_scalebar(ax0, cos_z, cs=cs)
        ax0.set_title("(a) WV 6.2 − IR 10.8", fontsize=10.8, fontweight="bold", color="#0f172a", pad=6)
        ax0.set_xticks([]); ax0.set_yticks([])
        fig.savefig(clip_out_dir / f"f{i}_btd.png", dpi=180, facecolor="#ffffff")
        plt.close(fig)

    if ffmpeg_bin is not None:
        for mode in ("ir", "btd"):
            subprocess.run(
                [
                    ffmpeg_bin, "-y", "-loglevel", "error", "-framerate", "2",
                    "-i", str(clip_out_dir / f"f%d_{mode}.png"),
                    "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2",
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
                    str(clip_out_dir / f"video_{mode}.mp4"),
                ],
                check=False,
            )

    area_raw40 = float((tot_raw40 / 6.0) * px_area_km2)
    area_imp40 = float((tot_imp40 / 6.0) * px_area_km2)
    area_v140 = float((tot_v140 / 6.0) * px_area_km2)
    area_nuc50 = float((tot_nuc50 / 6.0) * px_area_km2)
    kept_imp_vs_raw = 100.0 * tot_imp40 / max(tot_raw40, 1)
    lost_nuc_vs_imp = 100.0 * max(tot_imp40 - tot_nuc50, 0) / max(tot_imp40, 1)

    cat_map = {
        "convective": "CONV",
        "stratiform": "STRAT",
        "clutter_control": "QC/CTRL",
    }
    return {
        "clip_id": str(row["clip_id"]),
        "category": str(row["category"]),
        "cat_short": cat_map.get(str(row["category"]), "CASE"),
        "split": str(row["split"]),
        "label": f"{str(row['start_time'])[:16]} UTC · {lat_c:.1f}°N {lon_str}",
        "title": f"{row['clip_id']} ({lat_c:.1f}°N, {lon_str})",
        "meta": (
            f"Z≥40: Integrale {tot_raw40:,} px → Improved {tot_imp40:,} px ({kept_imp_vs_raw:.0f}%) "
            f"→ Base QI>0.2 {tot_v140:,} px → Nucleo 50 {tot_nuc50:,} px"
        ),
        "area_raw40_km2": round(area_raw40, 1),
        "area_imp40_km2": round(area_imp40, 1),
        "area_v140_km2": round(area_v140, 1),
        "area_nuc50_km2": round(area_nuc50, 1),
        "raw40_px": tot_raw40,
        "imp40_px": tot_imp40,
        "v140_px": tot_v140,
        "nuc50_px": tot_nuc50,
        "raw_gt5_px": tot_raw_gt5,
        "imp_gt5_px": tot_imp_gt5,
        "lost_nuc_pct": round(lost_nuc_vs_imp, 1),
        "dir": f"cases/{row['clip_id']}",
    }


def render_summary_chart(cases_meta: list[dict], out_png: Path) -> None:
    """Publication grouped bar chart comparing all 4 radar target strategies on convective cases."""
    conv = [c for c in cases_meta if c["imp40_px"] >= 500]
    labels = [f"{c['label'][:10]} ({c['title'].split('(')[-1].rstrip(')')})" for c in conv]
    y = np.arange(len(conv))
    raw_a = np.array([c["area_raw40_km2"] for c in conv])
    imp_a = np.array([c["area_imp40_km2"] for c in conv])
    v1_a = np.array([c["area_v140_km2"] for c in conv])
    nuc_a = np.array([c["area_nuc50_km2"] for c in conv])

    fig, ax = plt.subplots(figsize=(11.8, 6.8), facecolor="#ffffff")
    h = 0.20
    ax.barh(y - 1.5 * h, raw_a, height=h, color="#94a3b8", label="OPERA integrale ≥40 dBZ (grezzo, include clutter)")
    ax.barh(y - 0.5 * h, imp_a, height=h, color="#0284c7", label="OPERA improved ≥40 dBZ (QI > 0.05, post-clutter)")
    ax.barh(y + 0.5 * h, v1_a, height=h, color="#f59e0b", label="OPERA base v1 ≥40 dBZ (QI > 0.20, post-clutter)")
    ax.barh(y + 1.5 * h, nuc_a, height=h, color="#059669", label="Nucleo 50 (QI > 0.50, isteresi 50/40 dBZ)")

    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=8.6)
    ax.invert_yaxis()
    ax.set_xlabel("Area media per frame ≥40 dBZ (km²)", fontsize=10, fontweight="bold")
    ax.set_title("Confronto tra le 4 strategie di target radar OPERA sui sistemi convettivi", fontsize=11.5, fontweight="bold", pad=10)
    ax.set_xlim(0, max(raw_a) * 1.10)
    ax.grid(axis="x", linestyle=":", alpha=0.45)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="lower right", frameon=True, facecolor="#ffffff", edgecolor="#cbd5e1", fontsize=8.8)
    plt.tight_layout()
    fig.savefig(out_png, dpi=180, facecolor="#ffffff")
    plt.close(fig)


def write_unified_html(out_dir: Path, cases_meta: list[dict]) -> Path:
    tot_raw = sum(c["raw40_px"] for c in cases_meta)
    tot_imp = sum(c["imp40_px"] for c in cases_meta)
    tot_v1 = sum(c["v140_px"] for c in cases_meta)
    tot_nuc = sum(c["nuc50_px"] for c in cases_meta)
    imp_ret = 100.0 * tot_imp / max(tot_raw, 1)
    v1_ret = 100.0 * tot_v1 / max(tot_imp, 1)
    nuc_ret = 100.0 * tot_nuc / max(tot_imp, 1)

    html = f"""<!doctype html>
<html lang="it">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>OPERA–SEVIRI · Galleria Unificata (Integrale · Improved · Nucleo 50)</title>
<style>
  :root {{ --bg:#f8fafc; --card:#fff; --ink:#0f172a; --muted:#475569; --acc:#0284c7; --line:#e2e8f0; }}
  * {{ box-sizing:border-box; }}
  body {{ margin:0; font:15px/1.5 system-ui,-apple-system,sans-serif; background:var(--bg); color:var(--ink); }}
  header {{ background:#0f172a; color:#f8fafc; padding:18px 28px; }}
  header h1 {{ margin:0 0 4px; font-size:21px; }}
  header p {{ margin:0; color:#cbd5e1; font-size:13.5px; }}
  main {{ max-width:1700px; margin:0 auto; padding:20px 24px 60px; }}
  .panel {{ background:var(--card); border:1px solid var(--line); border-radius:10px; padding:16px 20px; margin-bottom:18px; }}
  .kpis {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(220px,1fr)); gap:12px; margin-bottom:16px; }}
  .kpi {{ background:var(--card); border:1px solid var(--line); border-radius:10px; padding:12px 14px; }}
  .kpi .v {{ font-size:21px; font-weight:700; color:var(--acc); }}
  .kpi .l {{ font-size:12px; color:var(--muted); }}
  #viewer {{ position:sticky; top:0; z-index:20; background:#fff; border:2px solid var(--acc); border-radius:10px; padding:14px; margin-bottom:18px; box-shadow:0 6px 18px rgba(15,23,42,.08); }}
  #viewer img {{ width:100%; border-radius:4px; background:#fff; display:block; }}
  .controls {{ display:flex; flex-wrap:wrap; align-items:center; gap:9px; margin-top:10px; }}
  button, a.btn, select {{ border:1px solid #cbd5e1; background:#f8fafc; color:#0f172a; padding:6px 11px; border-radius:6px; cursor:pointer; font:inherit; font-size:13px; text-decoration:none; }}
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
  .summary-img {{ width:100%; max-width:1150px; display:block; margin:0 auto; }}
</style>
</head>
<body>
<header>
  <h1>OPERA–SEVIRI · Galleria Unificata (Campo Continuo Integrale · Improved · Nucleo 50)</h1>
  <p>(a) Campo radiometrico SEVIRI selezionabile (IR 10.8 µm / WV 6.2 − IR 10.8) · (b) OPERA DBZH integrale · (c) OPERA DBZH improved (QI &gt; 0.05, post-clutter) · (d) Nucleo 50 (QI &gt; 0.5, 50/40 dBZ)</p>
</header>
<main>
  <div class="kpis">
    <div class="kpi"><div class="v">{tot_raw:,} px</div><div class="l">OPERA integrale ≥40 dBZ (include clutter statico e QI≈0)</div></div>
    <div class="kpi"><div class="v">{tot_imp:,} px ({imp_ret:.1f}%)</div><div class="l">OPERA improved ≥40 dBZ (QI &gt; 0.05, post-clutter, anti-stuck)</div></div>
    <div class="kpi"><div class="v">{tot_v1:,} px ({v1_ret:.1f}%)</div><div class="l">OPERA base v1 ≥40 dBZ (QI &gt; 0.20, rispetto a improved)</div></div>
    <div class="kpi"><div class="v">{tot_nuc:,} px ({nuc_ret:.1f}%)</div><div class="l">Nucleo 50 residuo (rispetto a improved ≥40 dBZ)</div></div>
  </div>

  <div id="viewer">
    <div id="v-title" style="font-weight:700;margin-bottom:8px;">Seleziona un caso</div>
    <img id="v-img" src="" alt="Confronto unificato 4 pannelli">
    <div class="controls">
      <label for="rad-select" style="font-size:13px;font-weight:600;color:#334155;">Pannello (a):</label>
      <select id="rad-select">
        <option value="btd">WV 6.2 − IR 10.8 (BTD)</option>
        <option value="ir">IR 10.8 µm</option>
      </select>
      <button id="play-btn" class="primary">Play</button>
      <button id="prev-f">← Frame</button>
      <input id="f-slider" type="range" min="0" max="5" value="2" style="width:190px">
      <button id="next-f">Frame →</button>
      <span id="f-lbl" style="font-size:13px;color:#334155;font-weight:600;"></span>
      <a id="mp4-link" class="btn" href="#" target="_blank">Apri video MP4</a>
      <span id="v-meta" style="margin-left:auto;font-size:12px;color:#475569;"></span>
    </div>
  </div>

  <div class="panel">
    <h2 style="margin:0 0 10px;font-size:16px;">{len(cases_meta)} casi curati (ordinati per area improved ≥40 dBZ decrescente)</h2>
    <div class="filters">
      <button data-f="all" class="active">Tutti ({len(cases_meta)})</button>
      <button data-f="convective">Sistemi convettivi</button>
      <button data-f="stratiform">Stratiforme</button>
      <button data-f="clutter_control">Clutter alpino / Hard negative</button>
    </div>
    <div id="grid" class="grid"></div>
  </div>

  <div class="panel">
    <h2 style="margin:0 0 10px;font-size:16px;">Sintesi quantitativa tra le 4 strategie di target radar</h2>
    <img class="summary-img" src="strategies_comparison_summary.png" alt="Confronto quantitativo strategie radar">
  </div>
</main>
<script>
const CASES = {json.dumps(cases_meta, ensure_ascii=False)};
let cur = 0, fr = 2, mode = 'btd', filter = 'all', timer = null;
const vImg = document.getElementById('v-img');
const vTitle = document.getElementById('v-title');
const vMeta = document.getElementById('v-meta');
const radSel = document.getElementById('rad-select');
const fSlider = document.getElementById('f-slider');
const fLbl = document.getElementById('f-lbl');
const playBtn = document.getElementById('play-btn');
const mp4Link = document.getElementById('mp4-link');

function show() {{
  const c = CASES[cur];
  if (!c) return;
  fr = Math.max(0, Math.min(5, fr));
  vImg.src = c.dir + '/f' + fr + '_' + mode + '.png';
  mp4Link.href = c.dir + '/video_' + mode + '.mp4';
  vTitle.textContent = c.title;
  vMeta.textContent = c.meta;
  fSlider.value = fr;
  fLbl.textContent = 'Frame ' + (fr+1) + '/6 (t=' + (fr*15) + ' min)';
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
    d.innerHTML = `<img loading="lazy" src="${{c.dir}}/f2_${{mode}}.png" alt="${{c.clip_id}}">
      <div class="meta"><span class="badge b-${{c.category}}">${{c.cat_short}}</span><b>${{c.label}}</b><br>${{c.meta}}</div>`;
    d.onclick = () => {{ cur = idx; show(); window.scrollTo({{top:0,behavior:'smooth'}}); }};
    g.appendChild(d);
  }});
}}
radSel.onchange = () => {{ mode = radSel.value; show(); renderGrid(); }};
playBtn.onclick = () => {{
  if (timer) {{ clearInterval(timer); timer = null; playBtn.textContent = 'Play'; }}
  else {{ playBtn.textContent = 'Pausa'; timer = setInterval(() => {{ fr = (fr+1) % 6; show(); }}, 700); }}
}};
fSlider.oninput = () => {{ fr = Number(fSlider.value); show(); }};
document.getElementById('prev-f').onclick = () => {{ fr = (fr + 5) % 6; show(); }};
document.getElementById('next-f').onclick = () => {{ fr = (fr + 1) % 6; show(); }};
document.querySelectorAll('.filters button').forEach(b => b.onclick = () => {{
  filter = b.dataset.f;
  document.querySelectorAll('.filters button').forEach(x => x.classList.toggle('active', x === b));
  renderGrid();
}});
document.addEventListener('keydown', e => {{
  if (e.key === 'ArrowRight') {{ fr = (fr + 1) % 6; show(); }}
  else if (e.key === 'ArrowLeft') {{ fr = (fr + 5) % 6; show(); }}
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
    out_dir = args.out_dir or (ds_dir / "gallery_unified")
    out_dir.mkdir(parents=True, exist_ok=True)

    proto = json.loads((ds_dir / "protocol.json").read_text(encoding="utf-8"))
    opera_root = Path(proto["opera_root"])
    clutter_mask = np.load(ds_dir / "clutter_map_train_only.npz")["clutter_mask"]
    geom = np.load(ds_dir / "view_geometry.npz")
    x_wl, y_nu, geom_4ch = geom["x_wl"], geom["y_nu"], geom["geom_4ch"]

    cases_df = select_unified_cases(ds_dir, opera_root)
    print(f"[UnifiedGallery] Rendering {len(cases_df)} unified 4-panel cases (IR + BTD)...")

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
            meta = render_unified_case(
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
                    f"  [UnifiedGallery] {idx + 1}/{len(cases_df)} rendered "
                    f"({row['clip_id']} · raw40={meta['raw40_px']} imp40={meta['imp40_px']} nuc50={meta['nuc50_px']})"
                )
    finally:
        reader.close()

    cases_meta.sort(key=lambda c: (-c["area_imp40_km2"], -c["raw40_px"]))
    render_summary_chart(cases_meta, out_dir / "strategies_comparison_summary.png")
    idx_path = write_unified_html(out_dir, cases_meta)
    print(f"[DONE] Unified gallery written to {idx_path} ({len(cases_meta)} cases)")


if __name__ == "__main__":
    main()
