"""Render a new 24-case interactive gallery for the continuous OPERA DBZH field (t0 and t0+15m).

Selects 24 fresh examples completely disjoint from the 34 clips in ``gallery/``, computes the
7-step continuous radar sequence (6 synchronous 15-min frames ending at ``t0`` PLUS the future
nowcasting target at ``t0 + 15 min``) with ``qi_min = 0.05`` and temporal anti-stuck QC, renders
4-panel PNGs + H.264 MP4 animations sorted by descending convective surface area, and writes
``gallery_continuous/index.html``.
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
from matplotlib.colors import BoundaryNorm, LinearSegmentedColormap, ListedColormap, Normalize
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np
import pandas as pd
import xarray as xr

from emma_gpm.opera_dataset import (
    STATUS_ANOMALOUS_MASKED,
    STATUS_BORDER_UNDETECT_MASKED,
    STATUS_CLUTTER_MASKED,
    STATUS_DETECTED_VALID,
    STATUS_LOW_QI_MASKED,
    STATUS_NODATA,
    STATUS_UNDETECT_VALID,
    build_clip_opera_targets,
    precompute_crop_opera_subgrid,
)
from emma_gpm.seviri_clips import SeviriZarrClipReader


DEFAULT_DATASET_DIR = Path(
    r"E:\Datasets\Deep_convection\processed\opera_seviri_dataset_v1_20261220"
)
DEFAULT_SEVIRI_ROOT = Path(r"E:\Datasets\MSG-SEVIRI")

DBZH_COLORS = ListedColormap(
    [
        "#64d2ff", "#00a6fb", "#00d26a", "#22b14c", "#b5e61d",
        "#fff200", "#ff9f1c", "#ff5400", "#d90429", "#b5179e", "#e0aaff",
    ]
)
DBZH_BOUNDS = [0, 5, 10, 15, 20, 25, 30, 35, 40, 50, 60, 75]
DBZH_NORM = BoundaryNorm(DBZH_BOUNDS, len(DBZH_BOUNDS) - 1, clip=True)

BTD_VMIN = -25.0
BTD_VMAX = 3.0
BTD_CMAP = LinearSegmentedColormap.from_list(
    "btd_full",
    [
        (0.00, "#0f172a"),
        (0.36, "#3b6ea5"),
        (0.61, "#94c5d8"),
        (0.79, "#f8fafc"),
        (0.89, "#fb923c"),
        (1.00, "#b91c1c"),
    ],
)

QI_CMAP = LinearSegmentedColormap.from_list(
    "qi_cont",
    [(0.0, "#f59e0b"), (0.25, "#fde047"), (0.55, "#2dd4bf"), (1.0, "#1d4ed8")],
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


def select_fresh_continuous_examples(dataset_dir: Path, opera_root: Path) -> pd.DataFrame:
    """Pick 24 fresh examples disjoint from gallery/cases across Test 2023/2022, Val, and Train."""
    existing_ids: set[str] = set()
    old_cases = dataset_dir / "gallery" / "cases"
    if old_cases.exists():
        existing_ids = {p.name for p in old_cases.iterdir() if p.is_dir()}

    dfs = []
    for sp in ("test", "validation", "train"):
        mp = dataset_dir / "manifests" / f"{sp}.csv"
        if mp.exists():
            dfs.append(pd.read_csv(mp))
    pool = pd.concat(dfs, ignore_index=True)
    pool = pool[~pool["clip_id"].isin(existing_ids)].copy()
    pool["year"] = pd.to_datetime(pool["start_time"]).dt.year
    pool["day"] = pool["start_time"].astype(str).str[:10]

    # Verify all 7 OPERA H5 files (6 sync + 1 future t0+15m) exist
    def _has_all7(start_iso: str) -> bool:
        seq = pd.date_range(pd.Timestamp(start_iso), periods=7, freq="15min")
        return all(_opera_h5_path(opera_root, t).is_file() for t in seq)

    pool = pool[pool["start_time"].map(_has_all7)].reset_index(drop=True)

    picked: list[pd.DataFrame] = []
    used_ids: set[str] = set()

    def _take_diverse(sub: pd.DataFrame, n: int, sort_col: str) -> pd.DataFrame:
        sub_s = sub[~sub["clip_id"].isin(used_ids)].sort_values(sort_col, ascending=False)
        rows = []
        seen_days: set[str] = set()
        for _, r in sub_s.iterrows():
            if r["day"] in seen_days:
                continue
            seen_days.add(str(r["day"]))
            rows.append(r)
            used_ids.add(str(r["clip_id"]))
            if len(rows) >= n:
                break
        if len(rows) < n:
            for _, r in sub_s.iterrows():
                if str(r["clip_id"]) in used_ids:
                    continue
                rows.append(r)
                used_ids.add(str(r["clip_id"]))
                if len(rows) >= n:
                    break
        return pd.DataFrame(rows)

    # 12 convective_positive: 4 from Test 2023, 4 from Val/Test 2022 extra-Alpine, 4 from Summer Train 2022
    pos = pool[(pool["regime"] == "convective_positive") & (~pool["is_alpine"])]
    picked.append(_take_diverse(pos[(pos["split"] == "test") & (pos["year"] == 2023)], 4, "pos40_px"))
    picked.append(_take_diverse(pos[(pos["split"].isin(["test", "validation"])) & (pos["year"] == 2022)], 4, "pos40_px"))
    picked.append(_take_diverse(pos[pos["split"] == "train"], 4, "pos40_px"))

    # 5 hard_negative (cold anvils with minimal convection)
    hn = pool[pool["regime"] == "hard_negative"]
    picked.append(_take_diverse(hn[hn["split"].isin(["test", "validation"])], 5, "cold_frac"))

    # 4 stratiform_moderate (broad moderate rain shields 15-35 dBZ)
    sm = pool[pool["regime"] == "stratiform_moderate"]
    picked.append(_take_diverse(sm[sm["split"].isin(["test", "validation"])], 4, "strat_frac"))

    # 3 clear_low
    cl = pool[pool["regime"] == "clear_low"]
    picked.append(_take_diverse(cl[cl["split"].isin(["test", "validation"])], 3, "valid_frac_mean"))

    return pd.concat([p for p in picked if len(p)], ignore_index=True)


def render_continuous_clip(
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
    dp_y = float(np.nanmedian(geom_4ch[0, y0 : y0 + cs, x0 : x0 + cs]))
    dp_x = float(np.nanmedian(geom_4ch[1, y0 : y0 + cs, x0 : x0 + cs]))
    cos_z = float(np.nanmedian(geom_4ch[3, y0 : y0 + cs, x0 : x0 + cs]))
    px_area_km2 = 9.0 / max(cos_z, 0.25)
    arr_dy, arr_dx = dp_y * 12.0, dp_x * 12.0

    # 7 radar frames: 6 synchronous [0,15,30,45,60,75 min = t0] + 7th future [90 min = t0+15m]
    times7 = pd.date_range(pd.Timestamp(row["start_time"]), periods=7, freq="15min")
    h5_paths = [_opera_h5_path(opera_root, t) for t in times7]

    t_005 = build_clip_opera_targets(
        h5_paths, sub_map, clutter_mask_full=clutter_mask, qi_min=0.05, valid_frac_min=0.5
    )
    t_020 = build_clip_opera_targets(
        h5_paths, sub_map, clutter_mask_full=clutter_mask, qi_min=0.20, valid_frac_min=0.5
    )

    valid = t_005["valid_mask"]
    status = t_005["status"]
    zmax = t_005["z_max_dbz"].astype(np.float32)
    zmean = t_005["z_mean_dbz"].astype(np.float32)
    qi_m = t_005["qi_mean"].astype(np.float32)

    valid_020 = t_020["valid_mask"]
    zmax_020 = t_020["z_max_dbz"].astype(np.float32)

    frame_names: list[str] = []
    sev_indices = [0, 3, 6, 9, 12, 15, 15]  # frame 6 (t0+15m) overlays on last SEVIRI frame t0 (idx 15)

    for i, ts in enumerate(times7):
        is_future = i == 6
        s_idx = sev_indices[i]
        ir = clip[s_idx, 4]
        wv = clip[s_idx, 0]
        btd = wv - ir
        rel_min = i * 15 - 75  # -75, -60, -45, -30, -15, 0 (t0), +15 (t0+15m)
        step_tag = f"TARGET FUTURO t0+15 min ({ts:%Y-%m-%d %H:%M} UTC · sfondo SEVIRI a t0)" if is_future else (
            f"ULTIMO INPUT t0 ({ts:%Y-%m-%d %H:%M} UTC)" if i == 5 else f"t0{rel_min:+d} min ({ts:%Y-%m-%d %H:%M} UTC)"
        )

        fig, axes = plt.subplots(1, 4, figsize=(19.4, 5.45), facecolor="#f8fafc")

        v_i = valid[i] & np.isfinite(zmax[i])
        c40 = v_i & (zmax[i] >= 40.0)
        c35 = v_i & (zmax[i] >= 35.0)
        c40_020 = valid_020[i] & np.isfinite(zmax_020[i]) & (zmax_020[i] >= 40.0)
        n_c40 = int(c40.sum())
        n_c40_020 = int(c40_020.sum())

        # Panel 1: Continuous z_max_dbz (QI > 0.05) on IR 10.8
        ax0 = axes[0]
        ax0.imshow(ir, origin="upper", interpolation="nearest", cmap="gray_r", vmin=205, vmax=285)
        zp_max = np.where(v_i & (zmax[i] >= 2.0), np.clip(zmax[i], 0.0, 74.9), np.nan)
        im0 = ax0.imshow(zp_max, origin="upper", interpolation="nearest", cmap=DBZH_COLORS, norm=DBZH_NORM, alpha=0.86)
        cbar0 = fig.colorbar(im0, ax=ax0, fraction=0.044, pad=0.025, ticks=[5, 15, 25, 35, 40, 50, 60])
        cbar0.ax.tick_params(labelsize=7.5)
        cbar0.set_label("dBZ (z_max)", fontsize=7.5, labelpad=2)
        ax0.annotate(
            "",
            xy=(cs - 22 + arr_dx * 4, 30 + arr_dy * 4),
            xytext=(cs - 22, 30),
            arrowprops=dict(arrowstyle="->", color="#f8fafc", lw=2.0),
        )
        ax0.text(
            cs - 7, 10,
            f"parallasse 12km (non appl.)\ndy={arr_dy:+.1f}, dx={arr_dx:+.1f} px · ×4",
            color="white", fontsize=7.0, ha="right", va="top",
            bbox=dict(boxstyle="round,pad=0.22", fc="#0f172a", alpha=0.80, ec="#94a3b8", lw=0.6),
        )
        ax0.set_title(
            f"Campo continuo z_max_dbz (QI>0.05)\nZ≥40: {n_c40} px (vs QI>0.2: {n_c40_020} px)",
            fontsize=9.8, fontweight="bold", color="#991b1b" if is_future else "#065f46",
        )
        ax0.set_xticks([]); ax0.set_yticks([])

        # Panel 2: Continuous z_mean_dbz (footprint mean 3x3, 0..65 dBZ) on IR 10.8
        ax1 = axes[1]
        ax1.imshow(ir, origin="upper", interpolation="nearest", cmap="gray_r", vmin=205, vmax=285)
        zp_mean = np.where(valid[i] & np.isfinite(zmean[i]) & (zmean[i] >= 2.0), np.clip(zmean[i], 0.0, 74.9), np.nan)
        im1 = ax1.imshow(zp_mean, origin="upper", interpolation="nearest", cmap=DBZH_COLORS, norm=DBZH_NORM, alpha=0.86)
        cbar1 = fig.colorbar(im1, ax=ax1, fraction=0.044, pad=0.025, ticks=[5, 15, 25, 35, 40, 50, 60])
        cbar1.ax.tick_params(labelsize=7.5)
        cbar1.set_label("dBZ (z_mean)", fontsize=7.5, labelpad=2)
        ax1.set_title(
            f"Campo continuo z_mean_dbz (media 3×3)\nmax(z_mean)={np.nanmax(zmean[i]) if np.isfinite(zmean[i]).any() else 0.0:.1f} dBZ",
            fontsize=9.8, fontweight="bold", color="#0f172a",
        )
        ax1.set_xticks([]); ax1.set_yticks([])

        # Panel 3: WV 6.2 - IR 10.8 (-25..+3 K) + continuous Z>=35 / Z>=40 contours
        ax2 = axes[2]
        im2 = ax2.imshow(btd, origin="upper", interpolation="nearest", cmap=BTD_CMAP, vmin=BTD_VMIN, vmax=BTD_VMAX)
        cbar2 = fig.colorbar(im2, ax=ax2, fraction=0.044, pad=0.025)
        cbar2.set_ticks([-25, -15, -8, -3, 0, 3])
        cbar2.ax.tick_params(labelsize=7.5)
        cbar2.set_label("K", fontsize=7.5, labelpad=2)
        if c35.any():
            ax2.contour(c35.astype(float), levels=[0.5], colors=["#fde047"], linewidths=0.8, alpha=0.9)
        if c40.any():
            ax2.contour(c40.astype(float), levels=[0.5], colors=["#00f5d4"], linewidths=1.2)
        ax2.set_title(
            f"WV 6.2 − IR 10.8 (-25..+3 K) + contorni\nBTD max={np.nanmax(btd):+.1f} K{' (@ t0)' if is_future else ''}",
            fontsize=9.8, fontweight="bold", color="#0f172a",
        )
        ax2.set_xticks([]); ax2.set_yticks([])

        # Panel 4: Continuous QIND map on detected echoes + discrete status background
        ax3 = axes[3]
        bg_rgb = np.zeros((cs, cs, 3), dtype=np.float32)
        st_i = status[i]
        bg_rgb[st_i == STATUS_NODATA] = (0.20, 0.25, 0.33)
        bg_rgb[st_i == STATUS_BORDER_UNDETECT_MASKED] = (0.39, 0.45, 0.55)
        bg_rgb[st_i == STATUS_UNDETECT_VALID] = (0.89, 0.91, 0.94)
        bg_rgb[st_i == STATUS_LOW_QI_MASKED] = (0.58, 0.25, 0.05)  # QI <= 0.05
        bg_rgb[st_i == STATUS_CLUTTER_MASKED] = (0.86, 0.15, 0.15)
        bg_rgb[st_i == STATUS_ANOMALOUS_MASKED] = (0.66, 0.33, 0.97)
        ax3.imshow(bg_rgb, origin="upper", interpolation="nearest")
        q_det = np.where(st_i == STATUS_DETECTED_VALID, np.clip(qi_m[i], 0.05, 1.0), np.nan)
        im3 = ax3.imshow(q_det, origin="upper", interpolation="nearest", cmap=QI_CMAP, vmin=0.05, vmax=1.0)
        cbar3 = fig.colorbar(im3, ax=ax3, fraction=0.044, pad=0.025, ticks=[0.05, 0.2, 0.5, 0.8, 1.0])
        cbar3.ax.tick_params(labelsize=7.5)
        cbar3.set_label("QIND", fontsize=7.5, labelpad=2)
        n_det = int((st_i == STATUS_DETECTED_VALID).sum())
        n_q005 = int((st_i == STATUS_LOW_QI_MASKED).sum())
        n_clu = int((st_i == STATUS_CLUTTER_MASKED).sum())
        ax3.set_title(
            f"Qualità continua QIND + QC (QI>0.05)\necho={n_det:,} · QI≤0.05={n_q005:,} · clut={n_clu:,}",
            fontsize=9.8, fontweight="bold", color="#0f172a",
        )
        ax3.set_xticks([]); ax3.set_yticks([])

        cid = str(row["clip_id"])
        fig.suptitle(
            f"{cid}  |  {row['regime']} ({row['split']})  |  Frame {i+1}/7: {step_tag}  |  ({float(row['center_lat']):.1f}°N, {float(row['center_lon']):.1f}°E)",
            fontsize=11.8, fontweight="bold", color="#991b1b" if is_future else "#0f172a", y=0.982,
        )
        handles = [
            Patch(fc="#e2e8f0", ec="#94a3b8", label="undetect (0 dBZ)"),
            Patch(fc="#2dd4bf", label="echo valido QI>0.05 (peso continuo)"),
            Patch(fc="#92400e", label="QI≤0.05 (mascherato)"),
            Patch(fc="#dc2626", label="clutter / stuck (mascherato)"),
            Patch(fc="#a855f7", label="anomalo >75 dBZ"),
            Patch(fc="#334155", label="nodata"),
            Line2D([0], [0], color="#00f5d4", lw=1.8, label="Z≥40 dBZ (QI>0.05)"),
            Line2D([0], [0], color="#fde047", lw=1.4, label="Z≥35 dBZ (QI>0.05)"),
        ]
        fig.legend(
            handles=handles, loc="lower center", ncol=len(handles), frameon=False,
            fontsize=8.1, bbox_to_anchor=(0.5, 0.008), handlelength=1.8, columnspacing=1.1,
        )
        plt.tight_layout(rect=[0.0, 0.055, 1.0, 0.935])
        fname = f"f{i}.png"
        fig.savefig(clip_out_dir / fname, dpi=125)
        plt.close(fig)
        frame_names.append(fname)

    if ffmpeg_bin is not None and len(frame_names) >= 2:
        subprocess.run(
            [
                ffmpeg_bin, "-y", "-loglevel", "error", "-framerate", "2",
                "-i", str(clip_out_dir / "f%d.png"),
                "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2",
                "-c:v", "libx264", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
                str(clip_out_dir / "video.mp4"),
            ],
            check=False,
        )

    p40_sync_005 = int((valid[:6] & np.isfinite(zmax[:6]) & (zmax[:6] >= 40.0)).sum())
    p40_sync_020 = int((valid_020[:6] & np.isfinite(zmax_020[:6]) & (zmax_020[:6] >= 40.0)).sum())
    p40_t0 = int((valid[5] & np.isfinite(zmax[5]) & (zmax[5] >= 40.0)).sum())
    p40_fut = int((valid[6] & np.isfinite(zmax[6]) & (zmax[6] >= 40.0)).sum())
    area_km2 = float((p40_sync_005 / 6.0) * px_area_km2)

    short_names = {
        "convective_positive": "CONV+",
        "hard_negative": "HARD-NEG",
        "stratiform_moderate": "STRAT",
        "clear_low": "CLEAR",
    }
    reg = str(row["regime"])
    return {
        "clip_id": str(row["clip_id"]),
        "split": str(row["split"]),
        "regime": reg,
        "regime_short": short_names.get(reg, reg.upper()),
        "label": f"{str(row['split']).upper()} · {str(row['start_time'])[:16]}",
        "title": f"{row['clip_id']} ({reg}, {float(row['center_lat']):.1f}°N {float(row['center_lon']):.1f}°E)",
        "meta": (
            f"Area Z≥40 ≈ {area_km2:,.0f} km²/fr | sync Z≥40: {p40_sync_005:,} px (QI>0.2: {p40_sync_020:,}) | "
            f"t0={p40_t0} → t0+15m={p40_fut} px"
        ),
        "area_km2": round(area_km2, 1),
        "pos40_px": p40_sync_005,
        "fut_pos40_px": p40_fut,
        "cold_frac": float(row.get("cold_frac", 0.0)),
        "dir": f"cases/{row['clip_id']}",
        "frames": frame_names,
    }


def write_continuous_html(gallery_dir: Path, cases_meta: list[dict]) -> None:
    cases_json = json.dumps(cases_meta, ensure_ascii=False)
    tot_005 = sum(c["pos40_px"] for c in cases_meta)
    tot_fut = sum(c["fut_pos40_px"] for c in cases_meta)
    doc = f"""<!doctype html>
<html lang="it">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>OPERA–SEVIRI · Galleria Campo Continuo (Nuovi Esempi t0 &amp; t0+15m)</title>
<style>
  :root {{ --bg:#f4f7f9; --card:#fff; --ink:#0f172a; --muted:#475569; --acc:#0284c7; --fut:#b91c1c; --line:#d8e1e8; }}
  * {{ box-sizing:border-box; }}
  body {{ margin:0; font:15px/1.5 system-ui,-apple-system,sans-serif; background:var(--bg); color:var(--ink); }}
  header {{ background:#0f172a; color:#f8fafc; padding:20px 28px; }}
  header h1 {{ margin:0 0 6px; font-size:22px; }}
  header p {{ margin:0; color:#cbd5e1; font-size:13.5px; }}
  main {{ max-width:1700px; margin:0 auto; padding:20px 24px 60px; }}
  .panel {{ background:var(--card); border:1px solid var(--line); border-radius:10px; padding:16px 20px; margin-bottom:18px; }}
  .kpis {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(200px,1fr)); gap:12px; margin-bottom:16px; }}
  .kpi {{ background:var(--card); border:1px solid var(--line); border-radius:10px; padding:12px 14px; }}
  .kpi .v {{ font-size:21px; font-weight:700; color:var(--acc); }}
  .kpi .l {{ font-size:12px; color:var(--muted); }}
  #viewer {{ position:sticky; top:0; z-index:20; background:#fff; border:2px solid var(--acc); border-radius:10px; padding:14px; margin-bottom:18px; box-shadow:0 6px 18px rgba(15,23,42,.08); }}
  #viewer.future {{ border-color:var(--fut); }}
  #viewer img {{ width:100%; border-radius:6px; background:#e2e8f0; display:block; }}
  .controls {{ display:flex; flex-wrap:wrap; align-items:center; gap:9px; margin-top:10px; }}
  button, a.btn {{ border:1px solid #cbd5e1; background:#f8fafc; color:#0f172a; padding:6px 12px; border-radius:6px; cursor:pointer; font:inherit; font-size:13px; text-decoration:none; }}
  button.active, button.primary {{ background:var(--acc); color:#fff; border-color:var(--acc); }}
  button.fut-btn {{ border-color:#fca5a5; background:#fef2f2; color:#991b1b; font-weight:600; }}
  button.fut-btn.active {{ background:var(--fut); color:#fff; border-color:var(--fut); }}
  .filters {{ display:flex; flex-wrap:wrap; gap:8px; margin-bottom:12px; }}
  .grid {{ display:grid; grid-template-columns:repeat(auto-fill,minmax(350px,1fr)); gap:12px; }}
  .card {{ background:#fff; border:1px solid var(--line); border-radius:8px; overflow:hidden; cursor:pointer; transition:.12s; }}
  .card:hover {{ border-color:var(--acc); transform:translateY(-1px); }}
  .card.selected {{ border:2px solid var(--acc); }}
  .card img {{ width:100%; display:block; }}
  .card .meta {{ padding:8px 10px; font-size:12.5px; color:#334155; }}
  .badge {{ display:inline-block; padding:1px 6px; border-radius:4px; font-size:11px; font-weight:600; color:#fff; margin-right:5px; }}
  .b-convective_positive {{ background:#059669; }}
  .b-hard_negative {{ background:#2563eb; }}
  .b-stratiform_moderate {{ background:#d97706; }}
  .b-clear_low {{ background:#64748b; }}
</style>
</head>
<body>
<header>
  <h1>OPERA–SEVIRI · Galleria Campo Continuo DBZH (24 Nuovi Esempi · t0 e Target Futuro t0 + 15 min)</h1>
  <p>24 nuove clip disgiunte dalla galleria precedente · Campo continuo di colonna MaxZ (z_max_dbz e z_mean_dbz) con QI &gt; 0.05 post-clutter · 7 frame per clip (6 sincroni da t0−75m a t0 + 7° frame futuro t0+15m) · Ordinate per superficie Z≥40 dBZ decrescente</p>
</header>
<main>
  <div class="kpis">
    <div class="kpi"><div class="v">{len(cases_meta)} nuovi casi</div><div class="l">100% disgiunti dai 34 casi precedenti (2022 + 2023)</div></div>
    <div class="kpi"><div class="v">7 frame / clip</div><div class="l">t0−75m … t0 (sincroni) + t0+15m (nowcasting)</div></div>
    <div class="kpi"><div class="v">{tot_005:,} px</div><div class="l">Pixel Z≥40 dBZ continui (QI &gt; 0.05, senza buchi)</div></div>
    <div class="kpi"><div class="v">{tot_fut:,} px</div><div class="l">Pixel Z≥40 dBZ sul frame futuro t0 + 15 min</div></div>
  </div>

  <div id="viewer">
    <div id="v-title" style="font-weight:700;margin-bottom:8px;">Seleziona un caso</div>
    <img id="v-img" src="" alt="Anteprima campo continuo">
    <div class="controls">
      <button id="play-btn" class="primary">Play (7 frame)</button>
      <button id="prev-f">← Frame</button>
      <input id="f-slider" type="range" min="0" max="6" value="5" style="width:210px">
      <button id="next-f">Frame →</button>
      <button id="t0-btn">Vai a t0 (F6)</button>
      <button id="fut-btn" class="fut-btn">Target t0+15m (F7)</button>
      <span id="f-lbl" style="font-size:13px;color:#334155;font-weight:600;"></span>
      <a id="mp4-link" class="btn" href="#" target="_blank">Apri video MP4</a>
      <span id="v-meta" style="margin-left:auto;font-size:12.5px;color:#475569;"></span>
    </div>
  </div>

  <div class="panel">
    <h2 style="margin:0 0 10px;font-size:16px;">Nuovi esempi del campo continuo (ordinati per area convettiva Z≥40 dBZ decrescente)</h2>
    <div class="filters">
      <button data-f="all" class="active">Tutti ({len(cases_meta)})</button>
      <button data-f="convective_positive">Convective Positive</button>
      <button data-f="hard_negative">Hard Negative</button>
      <button data-f="stratiform_moderate">Stratiform</button>
      <button data-f="clear_low">Clear / Low</button>
    </div>
    <div id="grid" class="grid"></div>
  </div>
</main>
<script>
const CASES = {cases_json};
const STEP_LABELS = ['t0−75m','t0−60m','t0−45m','t0−30m','t0−15m','t0 (ultimo SEVIRI)','TARGET FUTURO t0+15m'];
let cur = 0, fr = 5, timer = null, filter = 'all';
const viewer = document.getElementById('viewer');
const vImg = document.getElementById('v-img');
const vTitle = document.getElementById('v-title');
const vMeta = document.getElementById('v-meta');
const fSlider = document.getElementById('f-slider');
const fLbl = document.getElementById('f-lbl');
const playBtn = document.getElementById('play-btn');
const mp4Link = document.getElementById('mp4-link');
const futBtn = document.getElementById('fut-btn');
const t0Btn = document.getElementById('t0-btn');

function show() {{
  const c = CASES[cur];
  if (!c) return;
  fr = Math.max(0, Math.min(c.frames.length - 1, fr));
  vImg.src = c.dir + '/' + c.frames[fr];
  mp4Link.href = c.dir + '/video.mp4';
  vTitle.textContent = c.title;
  vMeta.textContent = c.meta;
  fSlider.max = c.frames.length - 1;
  fSlider.value = fr;
  fLbl.textContent = 'Frame ' + (fr+1) + '/7 · ' + (STEP_LABELS[fr] || '');
  viewer.classList.toggle('future', fr === 6);
  futBtn.classList.toggle('active', fr === 6);
  t0Btn.classList.toggle('active', fr === 5);
  document.querySelectorAll('.card').forEach(el => el.classList.toggle('selected', Number(el.dataset.idx) === cur));
}}
function renderGrid() {{
  const g = document.getElementById('grid');
  g.innerHTML = '';
  CASES.forEach((c, idx) => {{
    if (filter !== 'all' && c.regime !== filter) return;
    const d = document.createElement('div');
    d.className = 'card' + (idx === cur ? ' selected' : '');
    d.dataset.idx = idx;
    d.innerHTML = `<img loading="lazy" src="${{c.dir}}/f5.png" alt="${{c.clip_id}}">
      <div class="meta"><span class="badge b-${{c.regime}}">${{c.regime_short}}</span><b>${{c.label}}</b><br>${{c.meta}}</div>`;
    d.onclick = () => {{ cur = idx; show(); window.scrollTo({{top:0,behavior:'smooth'}}); }};
    g.appendChild(d);
  }});
}}
playBtn.onclick = () => {{
  if (timer) {{ clearInterval(timer); timer = null; playBtn.textContent = 'Play (7 frame)'; }}
  else {{ playBtn.textContent = 'Pausa'; timer = setInterval(() => {{ fr = (fr+1) % CASES[cur].frames.length; show(); }}, 700); }}
}};
fSlider.oninput = () => {{ fr = Number(fSlider.value); show(); }};
document.getElementById('prev-f').onclick = () => {{ fr = (fr - 1 + CASES[cur].frames.length) % CASES[cur].frames.length; show(); }};
document.getElementById('next-f').onclick = () => {{ fr = (fr + 1) % CASES[cur].frames.length; show(); }};
t0Btn.onclick = () => {{ fr = 5; show(); }};
futBtn.onclick = () => {{ fr = 6; show(); }};
document.querySelectorAll('.filters button').forEach(b => b.onclick = () => {{
  filter = b.dataset.f;
  document.querySelectorAll('.filters button').forEach(x => x.classList.toggle('active', x === b));
  renderGrid();
}});
document.addEventListener('keydown', e => {{
  if (e.key === 'ArrowRight') {{ fr = (fr + 1) % CASES[cur].frames.length; show(); }}
  else if (e.key === 'ArrowLeft') {{ fr = (fr - 1 + CASES[cur].frames.length) % CASES[cur].frames.length; show(); }}
}});
renderGrid(); show();
</script>
</body>
</html>"""
    (gallery_dir / "index.html").write_text(doc, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Render 24 fresh continuous-field OPERA-SEVIRI examples")
    parser.add_argument("--dataset-dir", type=Path, default=DEFAULT_DATASET_DIR)
    parser.add_argument("--seviri-root", type=Path, default=DEFAULT_SEVIRI_ROOT)
    parser.add_argument("--out-dir", type=Path, default=None)
    args = parser.parse_args()

    ddir: Path = args.dataset_dir
    gdir: Path = args.out_dir or (ddir / "gallery_continuous")
    gdir.mkdir(parents=True, exist_ok=True)

    proto = json.loads((ddir / "protocol.json").read_text(encoding="utf-8"))
    opera_root = Path(proto["opera_root"])
    with np.load(ddir / "view_geometry.npz") as g:
        geom_4ch = np.asarray(g["geom_4ch"], dtype=np.float32)
        x_wl = np.asarray(g["x_wl"], dtype=np.float64)
        y_nu = np.asarray(g["y_nu"], dtype=np.float64)
    with np.load(ddir / "clutter_map_train_only.npz") as cd:
        clutter_mask = np.asarray(cd["clutter_mask"], dtype=bool)

    sample_zarr = next(args.seviri_root.glob("2022/*.zarr"))
    with xr.open_zarr(sample_zarr, consolidated=True) as z0:
        seviri_wkt = str(z0.attrs["projection_wkt"])

    selected = select_fresh_continuous_examples(ddir, opera_root)
    print(f"[ContinuousGallery] Selected {len(selected)} fresh clips disjoint from gallery/cases...", flush=True)

    ffmpeg_bin = shutil.which("ffmpeg")
    subgrid_cache: dict[tuple[int, int], dict] = {}
    reader = SeviriZarrClipReader(args.seviri_root, num_frames=16, cadence_minutes=5, crop_size=224)
    cases_meta: list[dict] = []
    try:
        for idx, (_, row) in enumerate(selected.iterrows(), 1):
            y0, x0 = int(row["y_nu0"]), int(row["x_wl0"])
            sm = subgrid_cache.get((y0, x0))
            if sm is None:
                sm = precompute_crop_opera_subgrid(
                    x_wl[x0 : x0 + 224], y_nu[y0 : y0 + 224], seviri_wkt, subgrid=3, halo_px=12
                )
                subgrid_cache[(y0, x0)] = sm
            meta = render_continuous_clip(
                row, reader, opera_root, sm, clutter_mask, geom_4ch,
                gdir / "cases" / str(row["clip_id"]), ffmpeg_bin=ffmpeg_bin,
            )
            cases_meta.append(meta)
            if idx % 6 == 0 or idx == len(selected):
                print(f"  [ContinuousGallery] {idx}/{len(selected)} rendered ({row['clip_id']})", flush=True)
    finally:
        reader.close()

    cases_meta.sort(key=lambda c: (-c["area_km2"], -c["pos40_px"], -c["fut_pos40_px"], -c["cold_frac"]))
    write_continuous_html(gdir, cases_meta)
    print(f"[DONE] Continuous gallery written to {gdir / 'index.html'} ({len(cases_meta)} fresh cases)", flush=True)


if __name__ == "__main__":
    main()
